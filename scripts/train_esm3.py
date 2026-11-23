#!/usr/bin/env python3
"""Train MLP on ESM3 (seq+structure) embeddings using Milestone 2's CD-HIT split.

For each dataset (PXD / MSV7 / MSV8) we take the SAME train/test assignment Dukka's
CD-HIT clustering produced for Milestone 2 (data_cdhit/levels.csv.gz, level='high').
That way the only variable between Milestone 2 and Milestone 3 is the encoder:

    Milestone 2:  ESM-2 (1280-d, sequence only)       + CD-HIT split + same MLP
    Milestone 3:  ESM3  (1536-d, sequence+structure)  + CD-HIT split + same MLP

Sites whose proteins had no AlphaFold structure were dropped from the ESM3 embedding
store; they are reported as a per-dataset coverage number and excluded from both
train and test. That keeps the comparison honest.

Inputs
    outputs_esm3/embeddings.npy          float32 (n_sites, 1536)
    outputs_esm3/embedding_index.csv.gz  UniProt, Position_Old, Position_New
    data_cdhit/levels.csv.gz             dataset, level, split, UniProt, Position_Old, Target
"""
import argparse
import copy
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from sklearn.preprocessing import StandardScaler

DATASETS = ("PXD", "MSV7", "MSV8")


def gather(emb, rows):
    order = np.argsort(rows)
    out = np.empty((len(rows), emb.shape[1]), dtype=np.float32)
    out[order] = np.asarray(emb[rows[order]])
    return out


def best_threshold(y, p):
    ts = np.linspace(0.02, 0.98, 97)
    return float(ts[int(np.argmax([matthews_corrcoef(y, p >= t) for t in ts]))])


def score(y, p, t):
    pred = p >= t
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    return dict(MCC=matthews_corrcoef(y, pred), AUROC=roc_auc_score(y, p),
                AUPRC=average_precision_score(y, p), chance_AUPRC=float((y == 1).mean()),
                Sens=tp / max(tp + fn, 1), Spec=tn / max(tn + fp, 1),
                n_test=int(len(y)), n_test_pos=int((y == 1).sum()))


def fit_mlp(Xtr, ytr, Xva, yva, seed, device, epochs=100, patience=10, batch_size=1024):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(Xtr.shape[1], 512), nn.ReLU(), nn.Dropout(0.4),
                        nn.Linear(512, 1)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    pos_w = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1.0)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_w, device=device))
    Xt = torch.tensor(Xtr, dtype=torch.float32, device=device)
    yt = torch.tensor(ytr, dtype=torch.float32, device=device)
    Xv = torch.tensor(Xva, dtype=torch.float32, device=device)
    gen = torch.Generator().manual_seed(seed)
    best, state, bad, epochs_run = -1.0, None, 0, 0
    for epoch in range(1, epochs + 1):
        epochs_run = epoch
        net.train()
        perm = torch.randperm(len(Xt), generator=gen).to(device)
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            lossf(net(Xt[idx]).squeeze(1), yt[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            s = average_precision_score(yva, torch.sigmoid(net(Xv).squeeze(1)).cpu().numpy())
        if s > best:
            best, state, bad = s, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    net.eval()

    def predict(F):
        out = []
        with torch.no_grad():
            for i in range(0, len(F), 8192):
                chunk = torch.tensor(F[i:i + 8192], dtype=torch.float32, device=device)
                out.append(torch.sigmoid(net(chunk).squeeze(1)).cpu().numpy())
        return np.concatenate(out)
    return predict, epochs_run, float(best)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default=None, choices=["seq", "struct", "both"],
                    help="shortcut: picks per-mode defaults for --emb/--index/--out")
    ap.add_argument("--emb", default=None)
    ap.add_argument("--index", default=None)
    ap.add_argument("--levels", default="data_cdhit/levels.csv.gz")
    ap.add_argument("--level", default="high", choices=["high", "low"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--val_fraction", type=float, default=0.1,
                    help="fraction of TRAIN proteins carved out for early stopping")
    ap.add_argument("--ambiguous", choices=["drop", "positive"], default="drop")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    # Mode shortcut: pick canonical per-mode file paths unless explicitly set.
    if args.mode is not None:
        tag = args.mode
        if args.emb is None:    args.emb   = f"outputs_esm3/embeddings_{tag}.npy"
        if args.index is None:  args.index = f"outputs_esm3/embedding_index_{tag}.csv.gz"
        if args.out is None:    args.out   = f"outputs_esm3/results_cdhit_high_{tag}.csv"
    else:
        if args.emb is None:    args.emb   = "outputs_esm3/embeddings.npy"
        if args.index is None:  args.index = "outputs_esm3/embedding_index.csv.gz"
        if args.out is None:    args.out   = "outputs_esm3/results_cdhit_high.csv"

    if not torch.cuda.is_available() and not args.cpu:
        sys.exit("no GPU visible; pass --cpu to run on CPU anyway")
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    emb = np.load(args.emb, mmap_mode="r")
    idx = pd.read_csv(args.index)
    assert len(emb) == len(idx)
    row_of = {k: i for i, k in enumerate(zip(idx.UniProt, idx.Position_Old))}
    print(f"device: {device} | embeddings {emb.shape}", flush=True)
    print(f"split source: {args.levels} (level={args.level})\n", flush=True)

    lv = pd.read_csv(args.levels)
    lv = lv[lv.level == args.level].copy()
    if args.ambiguous == "drop":
        lv = lv[lv.Target != "Ambiguous"]
    lv["y"] = (lv.Target == "Positive").astype(int)
    if args.ambiguous == "positive":
        lv.loc[lv.Target == "Ambiguous", "y"] = 1

    rows = []
    for ds in DATASETS:
        h = lv[lv.dataset == ds].copy()
        h["row"] = [row_of.get(k) for k in zip(h.UniProt, h.Position_Old)]
        n_before = len(h)
        h = h[h.row.notna()].copy()
        h["row"] = h.row.astype(int)
        n_after = len(h)
        n_train = int((h.split == "train").sum())
        n_test = int((h.split == "test").sum())
        print(f"{ds}: {n_before:,} CD-HIT sites -> {n_after:,} with ESM3 embedding "
              f"({n_after/max(n_before,1):.1%}), "
              f"train={n_train:,} test={n_test:,}, "
              f"{int(h.y.sum()):,} positive, {h.UniProt.nunique():,} proteins", flush=True)

        fit = h[h.split == "train"].copy()
        te = h[h.split == "test"].copy()
        if len(fit) == 0 or len(te) == 0:
            print(f"  {ds}: empty train or test, skipping"); continue
        if fit.y.nunique() < 2 or te.y.nunique() < 2:
            print(f"  {ds}: degenerate labels, skipping"); continue
        assert not set(fit.UniProt) & set(te.UniProt), f"{ds}: train/test protein leak"

        # Carve validation OUT OF TRAIN at protein level. Deterministic by run seed.
        # Same RNG seed as Milestone 2's train_cdhit.py so the validation proteins
        # match exactly for each run.
        for run in range(args.runs):
            rng = np.random.default_rng(run)
            train_prot = np.array(sorted(set(fit.UniProt)))
            n_val = max(int(len(train_prot) * args.val_fraction), 1)
            val_prot = set(rng.choice(train_prot, size=n_val, replace=False))
            is_val = fit.UniProt.isin(val_prot).values
            tr_sub, va_sub = fit[~is_val], fit[is_val]
            if va_sub.y.nunique() < 2:
                print(f"  {ds} run {run}: degenerate val split, skipping"); continue

            t0 = time.time()
            Xtr = gather(emb, tr_sub.row.values)
            Xva = gather(emb, va_sub.row.values)
            Xte = gather(emb, te.row.values)
            sc = StandardScaler().fit(Xtr)
            Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
            pred, ep, best_val = fit_mlp(Xtr, tr_sub.y.values, Xva, va_sub.y.values,
                                         run, device)
            thr = best_threshold(va_sub.y.values, pred(Xva))
            m = score(te.y.values, pred(Xte), thr)
            rows.append(dict(dataset=ds, run=run, level=args.level,
                             threshold=round(thr, 2), n_train=len(tr_sub),
                             n_val=len(va_sub), epochs_run=ep,
                             best_val_auprc=round(best_val, 4), **m))
            print(f"  {ds} run {run}: MCC {m['MCC']:.3f}  AUROC {m['AUROC']:.3f}  "
                  f"AUPRC {m['AUPRC']:.3f} (chance {m['chance_AUPRC']:.2f})  "
                  f"{ep}ep  [{time.time()-t0:.0f}s]", flush=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)

    res = pd.DataFrame(rows)
    res.to_csv(args.out, index=False)
    print(f"\nsaved {args.out}")
    pd.set_option("display.width", 220)
    print("\nmean +/- std over seeds:")
    print(res.groupby("dataset")[["MCC", "AUROC"]].agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
