#!/usr/bin/env python3
"""Run frozen ESM-2 650M over the CD-HIT'd windows and store one vector per site.

Much simpler than the earlier extraction, because Dukka's files arrive already trimmed:
there is no FASTA to read and no truncation to do. We just push the 25,413 distinct
windows through the model and read off the residue each site points at.

Input   data_cdhit/sequences.csv.gz        seq_id, sequence
        data_cdhit/embedding_index.csv.gz  UniProt, Position_Old, Position_New, seq_id
Output  data_cdhit/embeddings.npy          float32 (197483, 1280), row-aligned to the index

Resumable: progress is kept in a companion .done.npy, so a walltime kill costs only the
batch in flight.
"""
import argparse
import os
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

MODEL_NAME = "facebook/esm2_t33_650M_UR50D"
HIDDEN = 1280
MAX_POSITIONAL = 1026      # ESM-2 ceiling, including the <cls> and <eos> markers


def batches_by_tokens(items, max_tokens):
    """Group windows into batches whose padded token count fits the budget.

    Everything in a batch is padded to the longest member, so the real cost is
    (longest + 2) x batch size. Items arrive sorted longest-first, which keeps
    similar lengths together and wastes very little on padding.
    """
    batch, longest = [], 0
    for item in items:
        tokens = len(item[1]) + 2
        if batch and max(longest, tokens) * (len(batch) + 1) > max_tokens:
            yield batch
            batch, longest = [], 0
        batch.append(item)
        longest = max(longest, tokens)
    if batch:
        yield batch


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default="data_cdhit")
    ap.add_argument("--max_tokens", type=int, default=8192,
                    help="padded tokens per batch; lower if the GPU runs out of memory")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--report_every", type=int, default=500)
    args = ap.parse_args()

    index = pd.read_csv(f"{args.data_dir}/embedding_index.csv.gz")
    seqs = pd.read_csv(f"{args.data_dir}/sequences.csv.gz")
    n_sites = len(index)
    print(f"{n_sites:,} sites across {len(seqs):,} distinct windows", flush=True)

    # Which output rows read from which window, and at which residue.
    # Position_New is 1-based, so subtract 1 for the index into the window.
    members = defaultdict(list)
    for row_i, (seq_id, pos_new) in enumerate(zip(index.seq_id, index.Position_New)):
        members[seq_id].append((row_i, pos_new - 1))

    sequence_of = dict(zip(seqs.seq_id, seqs.sequence))
    work = []
    for seq_id, mem in members.items():
        sequence = sequence_of[seq_id]
        assert len(sequence) + 2 <= MAX_POSITIONAL, f"window {seq_id} too long for ESM-2"
        for _row_i, within in mem:
            assert sequence[within] == "K", f"window {seq_id}: residue {within} is not a K"
        work.append((seq_id, sequence, mem))
    work.sort(key=lambda t: len(t[1]), reverse=True)   # longest first: OOM shows up at once

    out_path = f"{args.data_dir}/embeddings.npy"
    done_path = f"{args.data_dir}/embeddings.done.npy"
    if os.path.exists(out_path) and os.path.exists(done_path):
        emb = np.lib.format.open_memmap(out_path, mode="r+")
        done = np.load(done_path)
        assert emb.shape == (n_sites, HIDDEN) and len(done) == len(work), \
            "checkpoint does not match this index -- delete both files to start over"
        print(f"resuming: {int(done.sum()):,}/{len(work):,} windows already done", flush=True)
    else:
        emb = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32,
                                        shape=(n_sites, HIDDEN))
        done = np.zeros(len(work), dtype=bool)
        print(f"allocated {out_path} ({n_sites * HIDDEN * 4 / 1e9:.2f} GB)", flush=True)

    todo = [(i, s, m) for i, (sid, s, m) in enumerate(work) if not done[i]]
    if todo:
        from transformers import AutoModel, AutoTokenizer
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cpu":
            print("WARNING: no GPU visible -- this will take many hours", flush=True)
        tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModel.from_pretrained(MODEL_NAME).eval().to(device)
        if args.fp16 and device.type == "cuda":
            model = model.half()

        t0, processed, last_report, last_flush = time.time(), 0, 0, 0
        for batch in batches_by_tokens(todo, args.max_tokens):
            enc = tok([s for _, s, _ in batch], return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                hidden = model(**enc).last_hidden_state
            lengths = enc["attention_mask"].sum(1).tolist()
            for j, (work_i, sequence, mem) in enumerate(batch):
                residues = hidden[j, 1:lengths[j] - 1]       # strip <cls> and <eos>
                assert residues.shape[0] == len(sequence), "length mismatch after stripping"
                vectors = residues.float().cpu().numpy()
                for row_i, within in mem:
                    emb[row_i] = vectors[within]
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
        print(f"\nfinished in {(time.time()-t0)/60:.1f} min", flush=True)

    assert done.all(), f"{int((~done).sum()):,} windows still missing"
    arr = np.load(out_path, mmap_mode="r")
    sample = np.asarray(arr[::max(1, n_sites // 20000)])
    assert not np.isnan(sample).any(), "NaN present"
    assert not (np.abs(sample).sum(1) == 0).any(), "all-zero rows present"
    print(f"{out_path}: {arr.shape}, sampled std {sample.std():.4f}  "
          f"(earlier ESM-2 runs all gave ~0.28)")


if __name__ == "__main__":
    main()
