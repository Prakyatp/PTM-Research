#!/usr/bin/env python3
"""Run frozen ESM-2 650M over every site in the level files and store one 1280-d vector each.

Scans outputs/*_low_draw*.csv and outputs/*_high_*.csv, takes the union of their sites, and
embeds each one once. The union is what matters: the three Low draws share all their positives,
Low and High overlap heavily, and High A/B differ only in the contradictory sites, so 15 files
holding 177k rows collapse to about 70k distinct sites.

Truncation follows Dukka's trim_seq exactly (window 1023, 1-based positions):
    protein fits          -> use it whole
    site near the start   -> first 1023 residues
    site near the end     -> last 1023 residues
    otherwise             -> 1023 residues centred on the site

Sites sharing a window cost ONE forward pass between them -- every lysine of a short protein
shares a single pass, and only centred middle windows are per-site. That is why ~70k sites need
only ~14k passes.

Position_Old identifies the site in the full protein; Position_New indexes it inside the window.
After <cls>/<eos> are stripped, the vector is residues[Position_New - 1]. Two middle sites of one
protein both get Position_New = 512, so results are keyed by (UniProt, Position_Old), never by
Position_New.

Resumable: progress lives in a companion .done.npy, so a walltime kill costs only the batch in
flight. Re-running continues where it stopped.

Outputs
    outputs/embeddings.npy        float32 (n_sites, 1280), row-aligned to the index
    outputs/embeddings_index.csv  UniProt, Position_Old, Position_New, window_type
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_low import SITE_RESIDUE, load_fasta

MODEL_NAME = "facebook/esm2_t33_650M_UR50D"
HIDDEN = 1280
WINDOW = 1023
HALF = (WINDOW - 1) // 2
MAX_POSITIONAL = 1026          # ESM-2 ceiling, including <cls> and <eos>


def trim_one(seq, pos, window=WINDOW):
    """Port of Dukka's trim_seq. pos and the returned position are both 1-based."""
    length = len(seq)
    half = (window - 1) // 2
    if length <= window:
        return seq, pos, "full"
    if pos < window:
        return seq[:window], pos, "first"
    if pos - 1 > length - window:
        return seq[-window:], pos - (length - window), "last"
    return seq[pos - 1 - half: pos + half], half + 1, "middle"


def batches_by_tokens(items, max_tokens):
    """items: (window_seq, ...) sorted longest-first. Yields batches fitting the token budget."""
    batch, longest = [], 0
    for it in items:
        n = len(it[0]) + 2
        if batch and max(longest, n) * (len(batch) + 1) > max_tokens:
            yield batch
            batch, longest = [], 0
        batch.append(it)
        longest = max(longest, n)
    if batch:
        yield batch


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--levels_dir", default="outputs")
    ap.add_argument("--fasta", default="data/human.fasta.gz")
    ap.add_argument("--out", default="outputs/embeddings.npy")
    ap.add_argument("--index_out", default="outputs/embeddings_index.csv")
    ap.add_argument("--max_tokens", type=int, default=8192,
                    help="padded tokens per batch; lower it if the GPU runs out of memory")
    ap.add_argument("--fp16", action="store_true", help="half-precision forward pass (GPU only)")
    ap.add_argument("--report_every", type=int, default=250)
    args = ap.parse_args()

    fasta = load_fasta(args.fasta)

    # ---- union of every site across every level file --------------------------------------
    files = sorted(glob.glob(f"{args.levels_dir}/*_low_draw*.csv") +
                   glob.glob(f"{args.levels_dir}/*_high_*.csv"))
    if not files:
        sys.exit(f"no level files in {args.levels_dir}/ -- run build_low.py and build_high.py first")
    sites, total_rows = set(), 0
    for f in files:
        d = pd.read_csv(f, usecols=["UniProt", "Position_Old"])
        sites |= set(zip(d.UniProt, d.Position_Old))
        total_rows += len(d)
        print(f"  {os.path.basename(f):28s} {len(d):7,} rows")
    sites = sorted(sites)
    print(f"\n{len(files)} files, {total_rows:,} rows -> {len(sites):,} distinct sites")

    missing = {p for p, _ in sites} - set(fasta)
    assert not missing, f"{len(missing)} proteins absent from the FASTA, e.g. {sorted(missing)[:3]}"

    # ---- build the index and group sites by the window they share --------------------------
    idx_rows, windows = [], {}
    for row_i, (pid, pos) in enumerate(sites):
        seq = fasta[pid]
        assert 1 <= pos <= len(seq) and seq[pos - 1] == SITE_RESIDUE, \
            f"{pid}:{pos} is not a {SITE_RESIDUE} at a 1-based position"
        win, new_pos, wtype = trim_one(seq, pos)
        assert len(win) + 2 <= MAX_POSITIONAL, f"{pid}: window {len(win)} too long for ESM-2"
        assert win[new_pos - 1] == SITE_RESIDUE, f"{pid}:{pos} window index points elsewhere"
        start = pos - new_pos                      # 0-based offset of the window in the protein
        assert seq[start:start + len(win)] == win, f"{pid}:{pos} window is not a slice of the protein"
        idx_rows.append((pid, pos, new_pos, wtype))
        windows.setdefault((pid, start), []).append((row_i, new_pos - 1))

    idx = pd.DataFrame(idx_rows, columns=["UniProt", "Position_Old", "Position_New", "window_type"])
    print("window types:\n" + idx.window_type.value_counts().to_string())

    work = []
    for (pid, start), members in windows.items():
        seq = fasta[pid]
        win = seq[start:start + min(len(seq) - start, WINDOW)]
        work.append((win, members))
    work.sort(key=lambda t: len(t[0]), reverse=True)   # longest first: OOM shows up immediately
    n = len(idx)
    print(f"{len(work):,} unique windows (forward passes) for {n:,} sites")
    print(f"output will be {n * HIDDEN * 4 / 1e9:.2f} GB\n", flush=True)

    # ---- allocate or resume ----------------------------------------------------------------
    done_path = args.out.replace(".npy", ".done.npy")
    if os.path.exists(args.out) and os.path.exists(done_path):
        emb = np.lib.format.open_memmap(args.out, mode="r+")
        done = np.load(done_path)
        assert emb.shape == (n, HIDDEN) and len(done) == len(work), \
            "checkpoint does not match this index -- delete it and the .npy to start over"
        print(f"resuming: {int(done.sum()):,}/{len(work):,} windows already done", flush=True)
    else:
        emb = np.lib.format.open_memmap(args.out, mode="w+", dtype=np.float32, shape=(n, HIDDEN))
        done = np.zeros(len(work), dtype=bool)

    todo = [(w, m, i) for i, (w, m) in enumerate(work) if not done[i]]
    if todo:
        from transformers import AutoModel, AutoTokenizer
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cpu":
            print("WARNING: no GPU visible -- this will take many hours on CPU", flush=True)
        tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModel.from_pretrained(MODEL_NAME).eval().to(device)
        if args.fp16 and device.type == "cuda":
            model = model.half()
        assert model.config.hidden_size == HIDDEN

        t0, processed, last_report, last_flush = time.time(), 0, 0, 0
        for batch in batches_by_tokens(todo, args.max_tokens):
            enc = tok([b[0] for b in batch], return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                hidden = model(**enc).last_hidden_state
            lengths = enc["attention_mask"].sum(1).tolist()
            for j, (win, members, work_i) in enumerate(batch):
                residues = hidden[j, 1:lengths[j] - 1]          # strip <cls> and <eos>
                assert residues.shape[0] == len(win), \
                    f"length mismatch: {residues.shape[0]} vs {len(win)}"
                vecs = residues.float().cpu().numpy()
                for row_i, within in members:
                    emb[row_i] = vecs[within]
                done[work_i] = True
            processed += len(batch)
            if processed - last_flush >= 1000:
                emb.flush(); np.save(done_path, done); last_flush = processed
            if processed - last_report >= args.report_every:
                el = time.time() - t0
                print(f"  {processed:,}/{len(todo):,} windows  {el/60:.1f} min  "
                      f"eta {(len(todo)-processed)/(processed/el)/60:.0f} min", flush=True)
                last_report = processed
        emb.flush(); np.save(done_path, done)
        print(f"\nfinished {processed:,} windows in {(time.time()-t0)/60:.1f} min", flush=True)
    else:
        print("every window already done")

    assert done.all(), f"{int((~done).sum())} windows still missing"
    idx.to_csv(args.index_out, index=False)
    arr = np.load(args.out, mmap_mode="r")
    step = max(1, n // 20000)
    sample = np.asarray(arr[::step])
    assert not np.isnan(sample).any(), "NaN present -- extraction incomplete"
    assert not (np.abs(sample).sum(1) == 0).any(), "all-zero rows present"
    print(f"\n{args.out}: {arr.shape}, sampled std {sample.std():.4f} "
          f"(earlier runs both gave ~0.28)")
    print(f"{args.index_out}: {n:,} rows")


if __name__ == "__main__":
    main()
