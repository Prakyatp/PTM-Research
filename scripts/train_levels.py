#!/usr/bin/env python3
"""Level cross-testing: train on one level, test on the other, per dataset.

Produces the 2x2 matrices Dukka asked for (rows = training level, columns = testing level),
reported as MCC mean +/- std over 3 runs. One matrix per dataset per High variant, so six in all.

Leakage control
---------------
Every protein appearing in ANY level of a dataset (all three Low draws plus both High variants)
is assigned to exactly one fold, once. A cell trains on the training level's sites outside fold
k and tests on the testing level's sites inside fold k, so a protein can never be trained on for
one level and tested on for the other. This is asserted per cell, not assumed.

The three runs
--------------
Run i uses Low draw i, fold i and seed i. So the spread across runs reflects three things at
once: which negatives were randomly drawn, which proteins were held out, and how the MLP was
initialised. High is a fixed dataset, so for High->High only the fold and the seed vary.

Baselines reported alongside the MLP
------------------------------------
  flags : logistic regression on k_first / k_second_last ALONE. Low gets no positional
          balancing, so a model there could separate the classes on tryptic digestion artefacts
          rather than acetylation. This measures exactly how much of the score that explains.
  chance: the positive rate of the test set. Low is 1:1 so chance AUPRC is 0.50, while High runs
          1:1.3 to 1:6, so AUPRC is NOT comparable across cells. MCC and AUROC are.
"""
import argparse
import copy
import itertools
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from sklearn.preprocessing import StandardScaler

DATASETS = ("PXD", "MSV7", "MSV8")
LEVELS = ("low", "high")


def gather(emb, rows):
    """emb[rows] for a memmap: read in sorted order (fast), return in the caller's order."""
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


def fit_mlp(Xtr, ytr, Xva, yva, seed, device, epochs, patience, batch_size):
    """1280 -> 512 -> 1, dropout 0.4, AdamW, pos_weight, early stopping on validation AUPRC."""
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
    best, state, bad = -1.0, None, 0
    for _ in range(epochs):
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
    return predict


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emb", default="outputs/embeddings.npy")
    ap.add_argument("--index", default="outputs/embeddings_index.csv")
    ap.add_argument("--levels_dir", default="outputs")
    ap.add_argument("--out", default="outputs/level_matrix_results.csv")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--high_variants", nargs="+", default=["A", "B"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--runs", type=int, default=3, help="Dukka asked for 3")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    idx = pd.read_csv(args.index)
    emb = np.load(args.emb, mmap_mode="r")
    assert len(idx) == len(emb), f"index {len(idx):,} vs embeddings {len(emb):,}"
    row_of = {k: i for i, k in enumerate(zip(idx.UniProt, idx.Position_Old))}
    print(f"device: {device} | embeddings {emb.shape}\n", flush=True)

    def load(path):
        t = pd.read_csv(path)
        missing = [k for k in zip(t.UniProt, t.Position_Old) if k not in row_of]
        assert not missing, f"{path}: {len(missing)} sites absent from the store, e.g. {missing[:3]}"
        t["row"] = [row_of[k] for k in zip(t.UniProt, t.Position_Old)]
        t["y"] = (t.Target == "Positive").astype(int)
        return t

    rows = []
    for ds, hv in itertools.product(args.datasets, args.high_variants):
        lows = [load(f"{args.levels_dir}/{ds}_low_draw{i}.csv") for i in range(args.runs)]
        high = load(f"{args.levels_dir}/{ds}_high_{hv}.csv")
        print(f"===== {ds}  (High variant {hv})")
        print(f"  low  draw0: {len(lows[0]):,} sites, {int(lows[0].y.sum()):,} pos, "
              f"{lows[0].UniProt.nunique():,} proteins")
        print(f"  high {hv}   : {len(high):,} sites, {int(high.y.sum()):,} pos, "
              f"{high.UniProt.nunique():,} proteins", flush=True)

        # One fold assignment per dataset, over every protein in any level.
        proteins = np.array(sorted(set(high.UniProt).union(*[set(l.UniProt) for l in lows])))
        np.random.default_rng(0).shuffle(proteins)
        fold_of = {p: i % args.folds for i, p in enumerate(proteins)}

        for tr_lv, te_lv in itertools.product(LEVELS, LEVELS):
            for run in range(args.runs):
                k = run % args.folds
                tr_t = lows[run] if tr_lv == "low" else high
                te_t = lows[run] if te_lv == "low" else high
                tr_fold = tr_t.UniProt.map(fold_of).values
                te_fold = te_t.UniProt.map(fold_of).values

                rng = np.random.default_rng(1000 + run)
                train_prots = np.array([p for p in proteins if fold_of[p] != k])
                val_prots = set(rng.choice(train_prots, size=max(len(train_prots) // 10, 1),
                                           replace=False))
                is_val = tr_t.UniProt.isin(val_prots).values
                tr_m = (tr_fold != k) & ~is_val
                va_m = (tr_fold != k) & is_val
                te_m = te_fold == k
                if te_m.sum() == 0 or len(np.unique(te_t.y.values[te_m])) < 2 or va_m.sum() == 0:
                    print(f"  {tr_lv}->{te_lv} run {run}: skipped, fold unusable")
                    continue
                assert not (set(tr_t.UniProt[tr_m | va_m]) & set(te_t.UniProt[te_m])), \
                    "protein leaked between train and test"

                t0 = time.time()
                ytr, yva, yte = tr_t.y.values[tr_m], tr_t.y.values[va_m], te_t.y.values[te_m]
                common = dict(dataset=ds, high_variant=hv, train=tr_lv, test=te_lv,
                              run=run, fold=k, n_train=int(tr_m.sum()))

                # MLP on the frozen ESM-2 embeddings
                Xtr = gather(emb, tr_t.row.values[tr_m])
                Xva = gather(emb, tr_t.row.values[va_m])
                Xte = gather(emb, te_t.row.values[te_m])
                sc = StandardScaler().fit(Xtr)
                Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
                pred = fit_mlp(Xtr, ytr, Xva, yva, run, device,
                               args.epochs, args.patience, args.batch_size)
                thr = best_threshold(yva, pred(Xva))
                m = score(yte, pred(Xte), thr)
                rows.append(dict(model="MLP-esm", threshold=round(thr, 2), **common, **m))
                mcc_mlp = m["MCC"]

                # positional-flags-only baseline: how much is just tryptic digestion?
                FL = ["k_first", "k_second_last"]
                Ftr, Fva, Fte = tr_t[FL].values[tr_m], tr_t[FL].values[va_m], te_t[FL].values[te_m]
                lr = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Ftr, ytr)
                pf = lr.predict_proba(Fte)[:, 1]
                thr_f = best_threshold(yva, lr.predict_proba(Fva)[:, 1])
                mf = score(yte, pf, thr_f)
                rows.append(dict(model="flags-only", threshold=round(thr_f, 2), **common, **mf))

                print(f"  {tr_lv:4s}->{te_lv:4s} run {run}: MCC {mcc_mlp:.3f}  "
                      f"AUROC {m['AUROC']:.3f}  AUPRC {m['AUPRC']:.3f} "
                      f"(chance {m['chance_AUPRC']:.2f})  flags-MCC {mf['MCC']:.3f}  "
                      f"[{time.time()-t0:.0f}s]", flush=True)
                pd.DataFrame(rows).to_csv(args.out, index=False)
        print()

    res = pd.DataFrame(rows)
    res.to_csv(args.out, index=False)
    pd.set_option("display.width", 220)
    print(f"Saved per-run results to {args.out}\n")
    for (ds, hv), g in res[res.model == "MLP-esm"].groupby(["dataset", "high_variant"]):
        piv_m = g.pivot_table(index="train", columns="test", values="MCC", aggfunc="mean")
        piv_s = g.pivot_table(index="train", columns="test", values="MCC", aggfunc="std")
        print(f"===== {ds}  High variant {hv}   MCC (rows = train, cols = test)")
        for tr in piv_m.index:
            print("   " + "  ".join(f"{tr:>5s}->{te:<5s} {piv_m.loc[tr,te]:.3f} +/- "
                                    f"{piv_s.loc[tr,te]:.3f}" for te in piv_m.columns))
        print()


if __name__ == "__main__":
    main()
