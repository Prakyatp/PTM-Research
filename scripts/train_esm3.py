#!/usr/bin/env python3
"""Train MLP on ESM3 (seq+structure) embeddings; mirror Milestone 2's ESM-2 run exactly.

For each dataset (PXD / MSV7 / MSV8), train on High-B train, test on High-B test, over
3 seeds. Same architecture (1536->512->1), same loss, same early stopping, same metric
reporting as train_cdhit.py. The ONLY things that differ from the ESM-2 run are the
input dimension (1536 vs 1280) and the embeddings themselves. Any change in MCC/AUROC
is attributable to the sequence+structure encoder.

Inputs
    outputs_esm3/embeddings.npy          float32 (n_sites, 1536)
    outputs_esm3/embedding_index.csv.gz  UniProt, Position_Old, Position_New
    outputs/{DS}_high_B.csv              our Milestone 2 High-B labels

The embedding store already excludes Ambiguous rows (filtered in extract_esm3.py).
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
    ap.add_argument("--emb", default="outputs_esm3/embeddings.npy")
    ap.add_argument("--index", default="outputs_esm3/embedding_index.csv.gz")
    ap.add_argument("--high_dir", default="outputs")
    ap.add_argument("--high_variant", default="B")
    ap.add_argument("--out", default="outputs_esm3/results_high_B.csv")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--val_fraction", type=float, default=0.1)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available() and not args.cpu:
        sys.exit("no GPU visible; pass --cpu to run on CPU anyway")
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    emb = np.load(args.emb, mmap_mode="r")
    idx = pd.read_csv(args.index)
    assert len(emb) == len(idx)
    row_of = {k: i for i, k in enumerate(zip(idx.UniProt, idx.Position_Old))}
    print(f"device: {device} | embeddings {emb.shape}\n", flush=True)

    rows = []
    for ds in DATASETS:
        h = pd.read_csv(f"{args.high_dir}/{ds}_high_{args.high_variant}.csv",
                        usecols=["UniProt", "Position_Old", "Target"])
        h = h[h.Target != "Ambiguous"].copy()
        h["y"] = (h.Target == "Positive").astype(int)
        # some sites' proteins had no structure and were excluded from the embedding store
        before = len(h)
        h["row"] = [row_of.get(k) for k in zip(h.UniProt, h.Position_Old)]
        h = h[h.row.notna()].copy()
        h["row"] = h.row.astype(int)
        print(f"{ds}: {before:,} sites -> {len(h):,} with structure "
              f"({len(h)/before:.1%}), "
              f"{int(h.y.sum()):,} positive, {h.UniProt.nunique():,} proteins", flush=True)

        # CV-free protein-level split: same as his CD-HIT style (random 80/20 over proteins)
        for run in range(args.runs):
            rng = np.random.default_rng(run)
            proteins = np.array(sorted(set(h.UniProt)))
            n_test = max(int(len(proteins) * 0.20), 1)
            test_prot = set(rng.choice(proteins, size=n_test, replace=False))
            train_prot = [p for p in proteins if p not in test_prot]
            n_val = max(int(len(train_prot) * args.val_fraction), 1)
            val_prot = set(rng.choice(np.array(train_prot), size=n_val, replace=False))

            is_test = h.UniProt.isin(test_prot).values
            is_val = h.UniProt.isin(val_prot).values
            is_fit = ~(is_test | is_val)
            fit, va, te = h[is_fit], h[is_val], h[is_test]
            if va.y.nunique() < 2 or te.y.nunique() < 2:
                print(f"  {ds} run {run}: skipped, degenerate split"); continue
            assert not (set(fit.UniProt) | set(va.UniProt)) & set(te.UniProt), "leak"

            t0 = time.time()
            Xtr = gather(emb, fit.row.values)
            Xva = gather(emb, va.row.values)
            Xte = gather(emb, te.row.values)
            sc = StandardScaler().fit(Xtr)
            Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
            pred, ep, best_val = fit_mlp(Xtr, fit.y.values, Xva, va.y.values, run, device)
            thr = best_threshold(va.y.values, pred(Xva))
            m = score(te.y.values, pred(Xte), thr)
            rows.append(dict(dataset=ds, run=run, high_variant=args.high_variant,
                             threshold=round(thr, 2), n_train=len(fit), epochs_run=ep,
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
