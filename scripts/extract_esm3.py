#!/usr/bin/env python3
"""Run frozen ESM3 over our High proteins and save one 1536-d vector per site.

This version does three things the first pass didn't:

  1. Loads the FULL BACKBONE (N, CA, C) from structure/alphafold_backbone.csv.gz
     instead of just CA. The previous CA-only run silently neutralised the
     structure track because ESM3's VQ-VAE needs 3 atoms to build a per-residue
     frame (see esm/models/vqvae.py line 213: `assert ..., "need N, CA, C"`).

  2. Fills the atom37 slots 0, 1, 2 with N, CA, C respectively. The remaining 34
     slots stay NaN (sidechain atoms are optional for ESM3 and tokenisation
     still works without them).

  3. Supports three ablation modes via --mode:

       seq      sequence only, no structure passed             -> ESM3-sequence-only
       struct   structure only, sequence tokens replaced with  -> ESM3-structure-only
                mask tokens after model.encode()
       both     full multimodal (sequence + structure)         -> ESM3-both

Output goes to outputs_esm3/embeddings_{MODE}.npy and
outputs_esm3/embedding_index_{MODE}.csv.gz. Resumable via a per-mode
embeddings_{MODE}.done.npy state file.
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
HIDDEN = 1536
WINDOW = 2048
HALF = (WINDOW - 1) // 2

# atom37 slot indices (N, CA, C, CB, O, ...)
SLOT_N, SLOT_CA, SLOT_C = 0, 1, 2
N_ATOMS_37 = 37


def trim_one(seq, pos):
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


def load_backbone(path):
    """{UniProt: (positions_1based, N_coords, CA_coords, C_coords)} from the backbone CSV."""
    print(f"loading {path} ...", flush=True)
    d = pd.read_csv(path)
    needed = ["UniProt", "Position", "N_x", "N_y", "N_z",
              "CA_x", "CA_y", "CA_z", "C_x", "C_y", "C_z"]
    for c in needed:
        if c not in d.columns:
            sys.exit(f"{path} is missing column {c!r}; did you run parse_pdb_backbone.py?")
    out = {}
    for acc, g in d.groupby("UniProt", sort=False):
        g = g.sort_values("Position")
        out[acc] = (
            g.Position.values,
            g[["N_x", "N_y", "N_z"]].values.astype(np.float32),
            g[["CA_x", "CA_y", "CA_z"]].values.astype(np.float32),
            g[["C_x", "C_y", "C_z"]].values.astype(np.float32),
        )
    print(f"  {len(out):,} proteins with N/CA/C backbone")
    return out


def resolve_mask_id(model):
    """Find ESM3's sequence-mask token id. Try constants first, fall back to tokenizer."""
    try:
        from esm.utils.constants import esm3 as C
        for name in ("SEQUENCE_MASK_TOKEN", "SEQ_MASK_TOKEN_ID", "MASK_TOKEN_ID"):
            if hasattr(C, name):
                v = getattr(C, name)
                if isinstance(v, int):
                    return v
    except Exception:
        pass
    try:
        tok = model.tokenizers.sequence
        if hasattr(tok, "mask_token_id"):
            return int(tok.mask_token_id)
    except Exception:
        pass
    # ESM-family common default
    return 32


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["seq", "struct", "both"],
                    help="which tracks to feed ESM3: sequence, structure, or both")
    ap.add_argument("--fasta", default="data/human.fasta.gz")
    ap.add_argument("--coords", default="structure/alphafold_backbone.csv.gz",
                    help="backbone CSV from parse_pdb_backbone.py (N/CA/C per residue)")
    ap.add_argument("--high_dir", default="outputs")
    ap.add_argument("--out_dir", default="outputs_esm3")
    ap.add_argument("--report_every", type=int, default=100)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    mode = args.mode

    # ---------- labels / sites ----------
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
    labels = labels[labels.Target != "Ambiguous"]
    print(f"{len(labels):,} site rows across {len(high_files)} High-B files", flush=True)

    fasta = load_fasta(args.fasta)

    # Structure is only loaded for modes that need it.
    coords_of = load_backbone(args.coords) if mode in ("struct", "both") else None

    before = labels.UniProt.nunique()
    labels = labels[labels.UniProt.isin(fasta)]
    if coords_of is not None:
        labels = labels[labels.UniProt.isin(coords_of)]
        reason = "no backbone"
    else:
        reason = "no FASTA"
    print(f"proteins: {before:,} -> {labels.UniProt.nunique():,} "
          f"after dropping {reason} ({len(labels):,} sites remain)")

    unique_sites = labels.drop_duplicates(["UniProt", "Position_Old"]).reset_index(drop=True)
    n_sites = len(unique_sites)
    print(f"distinct sites to embed: {n_sites:,}\n")

    # ---------- group sites by window ----------
    windows = defaultdict(list)
    for row_i, (acc, pos) in enumerate(zip(unique_sites.UniProt, unique_sites.Position_Old)):
        _, new_pos, start0, _ = trim_one(fasta[acc], int(pos))
        windows[(acc, start0)].append((row_i, new_pos - 1))

    work = []
    for (acc, start0), members in windows.items():
        seq = fasta[acc]
        window_seq = seq[start0: start0 + min(len(seq) - start0, WINDOW)]
        if coords_of is not None:
            positions_full, n_xyz, ca_xyz, c_xyz = coords_of[acc]
            mask = (positions_full >= start0 + 1) & (positions_full <= start0 + len(window_seq))
            assert mask.sum() == len(window_seq), \
                f"{acc}: coord/seq mismatch ({mask.sum()} vs {len(window_seq)})"
            win = (n_xyz[mask], ca_xyz[mask], c_xyz[mask])
        else:
            win = None
        for _row_i, within in members:
            assert window_seq[within] == "K", f"{acc}: window idx {within} is not K"
        work.append((acc, window_seq, win, members))
    work.sort(key=lambda t: len(t[1]), reverse=True)
    print(f"{len(work):,} unique windows (= forward passes)", flush=True)

    # ---------- memmap / resume ----------
    tag = mode
    out_path = f"{args.out_dir}/embeddings_{tag}.npy"
    done_path = f"{args.out_dir}/embeddings_{tag}.done.npy"
    if os.path.exists(out_path) and os.path.exists(done_path):
        emb = np.lib.format.open_memmap(out_path, mode="r+")
        done = np.load(done_path)
        assert emb.shape == (n_sites, HIDDEN) and len(done) == len(work), \
            f"resume shape mismatch; delete {out_path} and {done_path} to restart"
        print(f"resuming: {int(done.sum()):,}/{len(work):,} windows already done")
    else:
        emb = np.lib.format.open_memmap(out_path, mode="w+",
                                        dtype=np.float32, shape=(n_sites, HIDDEN))
        done = np.zeros(len(work), dtype=bool)

    if not torch.cuda.is_available():
        sys.exit("need a GPU -- submit as a GPU job")
    device = torch.device("cuda")
    print(f"device: {torch.cuda.get_device_name(0)}", flush=True)

    from esm.models.esm3 import ESM3
    from esm.sdk.api import ESMProtein
    print(f"loading {MODEL_NAME} ...", flush=True)
    model = ESM3.from_pretrained(MODEL_NAME).to(device).eval().float()
    MASK_ID = resolve_mask_id(model)
    print(f"mode = {mode}  (sequence mask token id = {MASK_ID})", flush=True)

    # ---------- forward passes ----------
    todo = [(i, w) for i, w in enumerate(work) if not done[i]]
    t0, last_report = time.time(), 0
    for n, (work_i, (acc, window_seq, win, members)) in enumerate(todo, 1):
        L = len(window_seq)

        # Build the ESMProtein input depending on mode.
        atom37 = None
        if win is not None:
            n_xyz, ca_xyz, c_xyz = win
            atom37 = torch.full((L, N_ATOMS_37, 3), float("nan"))
            atom37[:, SLOT_N, :]  = torch.from_numpy(n_xyz)
            atom37[:, SLOT_CA, :] = torch.from_numpy(ca_xyz)
            atom37[:, SLOT_C, :]  = torch.from_numpy(c_xyz)

        if mode == "seq":
            protein = ESMProtein(sequence=window_seq)
        else:
            protein = ESMProtein(sequence=window_seq, coordinates=atom37)

        with torch.no_grad():
            tok = model.encode(protein)
            seq_tok = tok.sequence.unsqueeze(0).to(device)
            if mode == "struct":
                # Blank out every real amino acid; keep the <bos> and <eos> boundaries
                # so position accounting still works. seq_tok is shape (1, L+2).
                mask_row = torch.full_like(seq_tok, MASK_ID)
                mask_row[0, 0]  = seq_tok[0, 0]           # keep <bos>
                mask_row[0, -1] = seq_tok[0, -1]          # keep <eos>
                seq_tok = mask_row
            fwd_kwargs = dict(sequence_tokens=seq_tok)
            if mode in ("struct", "both"):
                fwd_kwargs["structure_tokens"] = tok.structure.unsqueeze(0).to(device)
            out = model.forward(**fwd_kwargs)
            per_res = out.embeddings.squeeze(0)[1:-1]     # strip <bos>/<eos>

        if per_res.shape[0] != L:
            raise RuntimeError(f"{acc}: ESM3 returned {per_res.shape[0]} residues, expected {L}")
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

    # ---------- write index ----------
    emb.flush(); np.save(done_path, done)
    index_path = f"{args.out_dir}/embedding_index_{tag}.csv.gz"
    unique_sites[["UniProt", "Position_Old"]].assign(
        Position_New=[trim_one(fasta[u], int(p))[1]
                      for u, p in zip(unique_sites.UniProt, unique_sites.Position_Old)]
    ).to_csv(index_path, index=False, compression="gzip")

    arr = np.load(out_path, mmap_mode="r")
    sample = np.asarray(arr[::max(1, n_sites // 20000)])
    print(f"\n{out_path}: {arr.shape}, sampled std {sample.std():.4f}  (mode={mode})")
    print(f"{index_path}: {len(unique_sites):,} rows")


if __name__ == "__main__":
    main()
