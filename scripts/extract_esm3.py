#!/usr/bin/env python3
"""Run frozen ESM3 (open small) over our High proteins and save one 1536-d vector per site.

This is the multimodal analogue of extract_cdhit.py. Where that script took sequence only,
this one takes sequence PLUS structure (via CA coordinates from AlphaFold). ESM3 encodes
both and we read out the per-residue representation at every labelled K.

Pipeline, per protein:

    FASTA sequence   ─────────────────┐
                                      ├─►  ESM3 forward  ─►  per-residue (seq_len, 1536)
    AlphaFold CA coordinates  ────────┘      (frozen)

Sequence and coordinates must be aligned residue-for-residue. We already verified this
protein-by-protein in parse_pdb_coords.py, so we trust the alignment here.

Window: 2048 residues (ESM3's native training length). Centred on the site for long
proteins -- same trim_seq rule as the ESM-2 script, just a bigger window.

Resumable: progress tracked in a companion .done.npy so a walltime kill only loses the
batch in flight.

Outputs
    outputs_esm3/embeddings.npy          float32 (n_sites, 1536), row-aligned to the index
    outputs_esm3/embedding_index.csv.gz  dataset, UniProt, Position_Old, Position_New
"""
import argparse
import gzip
import os
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

MODEL_NAME = "esm3_sm_open_v1"
HIDDEN = 1536            # ESM3 small's per-residue dim
WINDOW = 2048            # native training length for open-small
HALF = (WINDOW - 1) // 2


def trim_one(seq, pos):
    """Same four-case rule we used for ESM-2, but with a 2048-residue window.

    Returns (window_seq, position_in_window, start_offset_0based, case).
    start_offset is where the window begins in the full protein (0-based).
    """
    L = len(seq)
    if L <= WINDOW:
        return seq, pos, 0, "full"
    if pos < WINDOW:
        return seq[:WINDOW], pos, 0, "first"
    if pos - 1 > L - WINDOW:
        return seq[-WINDOW:], pos - (L - WINDOW), L - WINDOW, "last"
    return seq[pos - 1 - HALF: pos + HALF], HALF + 1, pos - 1 - HALF, "middle"


def load_fasta(path):
    seqs, c, b = {}, None, []
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                if c is not None:
                    seqs[c] = "".join(b)
                parts = line[1:].split("|")
                c = parts[1] if len(parts) >= 2 and parts[0] in ("sp", "tr") else line[1:].split()[0]
                b = []
            elif line:
                b.append(line)
        if c is not None:
            seqs[c] = "".join(b)
    return seqs


def load_coords(path):
    """{UniProt: (positions_1based array, coords (N,3) array)} from the parsed CSV."""
    print(f"loading {path} ...", flush=True)
    d = pd.read_csv(path)
    out = {}
    for acc, g in d.groupby("UniProt", sort=False):
        g = g.sort_values("Position")
        out[acc] = (g.Position.values, g[["x", "y", "z"]].values.astype(np.float32))
    print(f"  {len(out):,} proteins with structure")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fasta", default="data/human.fasta.gz")
    ap.add_argument("--coords", default="structure/alphafold_coords.csv.gz")
    ap.add_argument("--high_dir", default="outputs",
                    help="where PXD_high_B.csv etc. live")
    ap.add_argument("--out_dir", default="outputs_esm3")
    ap.add_argument("--fp16", action="store_true",
                    help="half precision (recommended for A100 to fit memory)")
    ap.add_argument("--report_every", type=int, default=100)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # ---------- build the index of every site we need to embed --------------
    high_files = sorted(f for f in os.listdir(args.high_dir)
                        if f.endswith("_high_B.csv") and not f.startswith("Merged"))
    assert high_files, "no *_high_B.csv files found"
    frames = []
    for f in high_files:
        ds = f.split("_")[0]
        d = pd.read_csv(f"{args.high_dir}/{f}", usecols=["UniProt", "Position_Old", "Target"])
        d["dataset"] = ds
        frames.append(d)
    labels = pd.concat(frames, ignore_index=True)
    labels = labels[labels.Target != "Ambiguous"]      # ignore the 160/387/618 contradictory sites
    print(f"{len(labels):,} site rows across {len(high_files)} High-B files", flush=True)

    fasta = load_fasta(args.fasta)
    coords_of = load_coords(args.coords)

    # drop sites whose protein has no AlphaFold structure (the ~1% that 404'd or mismatched)
    before = labels.UniProt.nunique()
    labels = labels[labels.UniProt.isin(coords_of)]
    labels = labels[labels.UniProt.isin(fasta)]
    print(f"proteins: {before:,} -> {labels.UniProt.nunique():,} after dropping no-structure "
          f"({len(labels):,} sites remain)")

    # unique sites = (UniProt, Position_Old); extract once, reuse across (dataset, label) rows
    unique_sites = labels.drop_duplicates(["UniProt", "Position_Old"]).reset_index(drop=True)
    n_sites = len(unique_sites)
    print(f"distinct sites to embed: {n_sites:,}\n")

    # group by the window they share -- same cost-saving idea as ESM-2
    windows = defaultdict(list)       # (UniProt, window_start_0based) -> [(row_i, residue_index_0based)]
    for row_i, (acc, pos) in enumerate(zip(unique_sites.UniProt, unique_sites.Position_Old)):
        _, new_pos, start0, _ = trim_one(fasta[acc], int(pos))
        windows[(acc, start0)].append((row_i, new_pos - 1))

    work = []
    for (acc, start0), members in windows.items():
        seq = fasta[acc]
        window_seq = seq[start0: start0 + min(len(seq) - start0, WINDOW)]
        positions_full, xyz_full = coords_of[acc]
        # subset coords to the window. positions in coords are 1-based.
        win_mask = (positions_full >= start0 + 1) & (positions_full <= start0 + len(window_seq))
        win_coords = xyz_full[win_mask]
        assert win_coords.shape[0] == len(window_seq), \
            f"{acc}: coords/seq length mismatch after windowing ({win_coords.shape[0]} vs {len(window_seq)})"
        for _row_i, within in members:
            assert window_seq[within] == "K", f"{acc}: window idx {within} is not K"
        work.append((acc, window_seq, win_coords, members))
    work.sort(key=lambda t: len(t[1]), reverse=True)    # longest first, OOM surfaces early
    print(f"{len(work):,} unique windows (= forward passes)", flush=True)

    # ---------- allocate / resume the memmap ---------------------------------
    out_path = f"{args.out_dir}/embeddings.npy"
    done_path = f"{args.out_dir}/embeddings.done.npy"
    if os.path.exists(out_path) and os.path.exists(done_path):
        emb = np.lib.format.open_memmap(out_path, mode="r+")
        done = np.load(done_path)
        assert emb.shape == (n_sites, HIDDEN) and len(done) == len(work), \
            "resume shape mismatch -- delete the two files to restart"
        print(f"resuming: {int(done.sum()):,}/{len(work):,} windows already done")
    else:
        emb = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=(n_sites, HIDDEN))
        done = np.zeros(len(work), dtype=bool)

    # ---------- load the model -----------------------------------------------
    if not torch.cuda.is_available():
        sys.exit("need a GPU -- submit as a GPU job, don't run on the login node")
    device = torch.device("cuda")
    print(f"device: {torch.cuda.get_device_name(0)}", flush=True)

    # ESM3's own library handles the sequence + structure tokenisation. The high-level
    # forward_and_sample() is for generation; for embeddings we go one level down:
    # encode() turns the ESMProtein into tokenised tensors, then model.forward() returns
    # per-residue hidden states.
    from esm.models.esm3 import ESM3
    from esm.sdk.api import ESMProtein
    print(f"loading {MODEL_NAME} ...", flush=True)
    # ESM3's checkpoint stores weights in bfloat16 by default. Our input tensors
    # (sequence tokens, structure tokens, plddt rbf) come out of .encode() in
    # float32. That mismatch blows up inside plddt_projection. Force the whole
    # model to the chosen precision so everything agrees.
    model = ESM3.from_pretrained(MODEL_NAME).to(device).eval()
    if args.fp16:
        model = model.half()
    else:
        model = model.float()        # cast bf16 weights -> fp32 to match inputs

    # ---------- forward passes -----------------------------------------------
    todo = [(i, w) for i, w in enumerate(work) if not done[i]]
    t0, last_report = time.time(), 0
    # ESM3 expects a full backbone coordinate tensor shaped (L, 37, 3) -- one slot per
    # atom in the "atom37" convention, even though we only have CA. The atom37 index
    # for CA is 1 (order: N, CA, C, CB, O, ...). Everything else is NaN, which is how
    # the library marks "atom not present" and skips those positions in normalization.
    ATOM37_CA = 1
    N_ATOMS_37 = 37

    for n, (work_i, (acc, window_seq, win_coords, members)) in enumerate(todo, 1):
        # win_coords: (L, 3) -> atom37 tensor (L, 37, 3) with CA filled, rest NaN
        L = win_coords.shape[0]
        atom37 = torch.full((L, N_ATOMS_37, 3), float("nan"))
        atom37[:, ATOM37_CA, :] = torch.from_numpy(win_coords)

        protein = ESMProtein(sequence=window_seq, coordinates=atom37)
        with torch.no_grad():
            tok = model.encode(protein)      # ESMProteinTensor on CPU
            # forward() expects tensors on the model's device, each shaped (1, L+2)
            out = model.forward(
                sequence_tokens=tok.sequence.unsqueeze(0).to(device),
                structure_tokens=tok.structure.unsqueeze(0).to(device),
            )
            # out.embeddings: (1, L+2, 1536) incl. <bos>/<eos>; strip them
            per_res = out.embeddings.squeeze(0)[1:-1]
        if per_res.shape[0] != len(window_seq):
            raise RuntimeError(f"{acc}: ESM3 returned {per_res.shape[0]} residues, expected {len(window_seq)}")
        vecs = per_res.float().cpu().numpy()
        for row_i, within in members:
            emb[row_i] = vecs[within]
        done[work_i] = True

        if n - last_report >= args.report_every or n == len(todo):
            emb.flush(); np.save(done_path, done)
            el = time.time() - t0
            rate = n / el
            eta = (len(todo) - n) / rate / 60 if rate else 0
            print(f"  {n:5,}/{len(todo):,}  {el/60:.1f} min  "
                  f"{rate:.2f} win/s  eta {eta:.0f} min", flush=True)
            last_report = n

    # ---------- write the index ----------------------------------------------
    emb.flush(); np.save(done_path, done)
    index_path = f"{args.out_dir}/embedding_index.csv.gz"
    unique_sites[["UniProt", "Position_Old"]].assign(
        Position_New=[trim_one(fasta[u], int(p))[1] for u, p in zip(unique_sites.UniProt, unique_sites.Position_Old)]
    ).to_csv(index_path, index=False, compression="gzip")

    arr = np.load(out_path, mmap_mode="r")
    sample = np.asarray(arr[::max(1, n_sites // 20000)])
    print(f"\n{out_path}: {arr.shape}, sampled std {sample.std():.4f}")
    print(f"{index_path}: {len(unique_sites):,} rows")


if __name__ == "__main__":
    main()
