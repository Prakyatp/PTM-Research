#!/usr/bin/env python3
"""Level cross-testing on Dukka's CD-HIT'd data: train on one level, test on the other.

Fills a 2x2 per dataset (rows = training level, columns = testing level), reported as
mean +/- std over N seeds.

Two things differ from the earlier version of this script:

  * The train/test split is HIS, not ours. He split by CD-HIT cluster, so there are no
    cross-validation folds to make -- each cell has one fixed training set and one fixed
    test set. The runs therefore vary only the network's random initialisation.

  * His files carry a third label, "Ambiguous". --ambiguous says what to do with it:
      drop     exclude those sites entirely (default)
      positive treat them as Positive
    Whatever is chosen applies to training and test alike, so a cell is never scored
    against labels the model was not trained to produce.

Low runs at 19-35 negatives per positive and High at 1.3-6.7, so AUROC is the comparable
number across cells; MCC is reported too but is sensitive to that ratio.
"""
import argparse
import copy
import itertools
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from sklearn.preprocessing import StandardScaler

LEVELS = ("low", "high")


def gather(emb, rows):
    """emb[rows] from a memmap: read in sorted order (fast), return in the caller's order."""
    order = np.argsort(rows)
    out = np.empty((len(rows), emb.shape[1]), dtype=np.float32)
    out[order] = np.asarray(emb[rows[order]])
    return out


def balance_1to1(df, rng):
    """Randomly undersample the majority class until the two classes are equal.

    Used to test whether the class ratio alone explains the difference between this
    data (Low at 19-35 negatives per positive) and the earlier run (Low forced to 1:1).
    Everything else -- the proteins, the splits, the CD-HIT clustering -- is untouched.
    """
    pos = df[df.y == 1]
    neg = df[df.y == 0]
    n = min(len(pos), len(neg))
    keep_pos = pos.iloc[rng.choice(len(pos), size=n, replace=False)]
    keep_neg = neg.iloc[rng.choice(len(neg), size=n, replace=False)]
    return pd.concat([keep_pos, keep_neg])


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
    # epochs_run is the epoch early stopping fired on, not the best one
    return predict, epochs_run, float(best)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default="data_cdhit",
                    help="holds embeddings.npy and embedding_index.csv.gz")
    ap.add_argument("--index", default=None,
                    help="embedding index; defaults to <data_dir>/embedding_index.csv.gz")
    ap.add_argument("--emb", default=None,
                    help="embedding matrix; defaults to <data_dir>/embeddings.npy")
    ap.add_argument("--levels", default=None,
                    help="level table to train on; defaults to <data_dir>/levels.csv.gz. "
                         "Point it at testing/levels_balanced.csv.gz for the 1:1 experiment. "
                         "If the file has a 'draw' column, run i uses draw i.")
    ap.add_argument("--out", default="data_cdhit/level_matrix_results.csv")
    ap.add_argument("--datasets", nargs="+", default=["PXD", "MSV7", "MSV8"],
                    help="add Merged if you want it; Dukka asked for each file individually")
    ap.add_argument("--ambiguous", choices=("drop", "positive"), default="drop")
    ap.add_argument("--runs", type=int, default=3, help="random seeds per cell")
    ap.add_argument("--balance", action="store_true",
                    help="undersample the majority class to exactly 1:1 in EVERY train and "
                         "test set. Isolates the effect of class ratio: everything else "
                         "(proteins, splits, CD-HIT) stays the same.")
    ap.add_argument("--shuffle", action="store_true",
                    help="NEGATIVE CONTROL: permute the labels within each "
                         "(dataset, level, split) group before training. Class balance is "
                         "preserved, so a correct pipeline must score AUROC ~0.50. Anything "
                         "higher means something is leaking.")
    ap.add_argument("--val_fraction", type=float, default=0.1,
                    help="share of TRAINING proteins held out for early stopping")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available() and not args.cpu:
        sys.exit(
            "\nNo GPU visible -- refusing to run.\n"
            "On CPU a single cell takes ~45 minutes instead of ~2 seconds, and a dropped\n"
            "SSH connection kills it. You are probably on the login node.\n\n"
            "  submit it instead:   sbatch scripts/train_only.sbatch\n"
            "  or grab a GPU:       srun --partition=tier3 --account=proteome \\\n"
            "                            --gres=gpu:a100:1 --time=01:00:00 --mem=64G --pty bash\n"
            "                       conda activate ptm   # the srun shell starts in base\n\n"
            "  if you really want CPU, pass --cpu\n")
    device = torch.device("cpu" if args.cpu else "cuda")
    labels = pd.read_csv(args.levels or f"{args.data_dir}/levels.csv.gz")
    has_draws = "draw" in labels.columns
    index = pd.read_csv(args.index or f"{args.data_dir}/embedding_index.csv.gz")
    emb = np.load(args.emb or f"{args.data_dir}/embeddings.npy", mmap_mode="r")
    assert len(index) == len(emb), f"index {len(index):,} vs embeddings {len(emb):,}"
    print(f"device: {device} | embeddings {emb.shape} | ambiguous -> {args.ambiguous}\n", flush=True)

    row_of = {k: i for i, k in enumerate(zip(index.UniProt, index.Position_Old))}

    # Apply the ambiguous policy once, up front, to training and test alike.
    if args.ambiguous == "drop":
        labels = labels[labels.Target != "Ambiguous"]
    else:
        labels = labels.copy()
        labels.loc[labels.Target == "Ambiguous", "Target"] = "Positive"
    labels["y"] = (labels.Target == "Positive").astype(int)
    labels["row"] = [row_of[k] for k in zip(labels.UniProt, labels.Position_Old)]

    if args.shuffle:
        # Permute WITHIN each group so every train/test set keeps its exact class balance.
        # A global shuffle would change the ratios and the control would measure the wrong thing.
        rng = np.random.default_rng(12345)
        labels["y"] = (labels.groupby(["dataset", "level", "split"], group_keys=False)
                             .y.transform(lambda v: rng.permutation(v.values)))
        print("*** NEGATIVE CONTROL: labels shuffled within each group. "
              "Expect AUROC ~0.50 everywhere. ***\n", flush=True)

    rows = []
    for dataset in args.datasets:
        sub = labels[labels.dataset == dataset]
        print(f"===== {dataset}")
        for level in LEVELS:
            for split in ("train", "test"):
                s = sub[(sub.level == level) & (sub.split == split)]
                print(f"  {level:4s} {split:5s}: {len(s):7,} sites, {int(s.y.sum()):6,} positive, "
                      f"{s.UniProt.nunique():5,} proteins")

        for train_level, test_level in itertools.product(LEVELS, LEVELS):
            tr_all_full = sub[(sub.level == train_level) & (sub.split == "train")]
            te_full = sub[(sub.level == test_level) & (sub.split == "test")]

            for run in range(args.runs):
                rng = np.random.default_rng(run)
                tr_all, te = tr_all_full, te_full
                if has_draws:
                    # pre-balanced table: each run uses its own draw
                    d = run % (labels.draw.max() + 1)
                    tr_all, te = tr_all[tr_all.draw == d], te[te.draw == d]
                if args.balance:
                    # a fresh draw each run, so the spread covers which negatives were kept
                    tr_all = balance_1to1(tr_all_full, rng)
                    te = balance_1to1(te_full, np.random.default_rng(1000 + run))

                # Hold out a slice of TRAINING proteins for early stopping. Protein-level,
                # so a protein is never split between fitting and validation.
                train_proteins = np.array(sorted(set(tr_all.UniProt)))
                n_val = max(int(len(train_proteins) * args.val_fraction), 1)
                val_proteins = set(rng.choice(train_proteins, size=n_val, replace=False))
                is_val = tr_all.UniProt.isin(val_proteins).values

                tr, va = tr_all[~is_val], tr_all[is_val]
                if va.y.nunique() < 2 or tr.y.nunique() < 2 or te.y.nunique() < 2:
                    print(f"  {train_level}->{test_level} run {run}: skipped, a split has one class")
                    continue
                assert not (set(tr.UniProt) | set(va.UniProt)) & set(te.UniProt), \
                    "protein leaked between train and test"

                t0 = time.time()
                Xtr, Xva, Xte = (gather(emb, tr.row.values),
                                 gather(emb, va.row.values),
                                 gather(emb, te.row.values))
                sc = StandardScaler().fit(Xtr)
                Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)

                predict, epochs_run, best_val = fit_mlp(
                    Xtr, tr.y.values, Xva, va.y.values, run, device,
                    args.epochs, args.patience, args.batch_size)
                thr = best_threshold(va.y.values, predict(Xva))
                m = score(te.y.values, predict(Xte), thr)
                rows.append(dict(dataset=dataset, train=train_level, test=test_level, run=run,
                                 ambiguous=args.ambiguous, shuffled=bool(args.shuffle),
                                 balanced=bool(args.balance),
                                 n_train=len(tr), epochs_run=epochs_run,
                                 best_val_auprc=round(best_val, 4),
                                 threshold=round(thr, 2), **m))
                print(f"  {train_level:4s}->{test_level:4s} run {run}: "
                      f"MCC {m['MCC']:.3f}  AUROC {m['AUROC']:.3f}  "
                      f"AUPRC {m['AUPRC']:.3f} (chance {m['chance_AUPRC']:.2f})  "
                      f"{epochs_run}ep  [{time.time()-t0:.0f}s]", flush=True)
                pd.DataFrame(rows).to_csv(args.out, index=False)
        print()

    res = pd.DataFrame(rows)
    res.to_csv(args.out, index=False)
    print(f"saved {args.out}\n")
    for metric in ("AUROC", "MCC"):
        print(f"########  {metric}  (mean +/- std over {args.runs} seeds)")
        for dataset, g in res.groupby("dataset"):
            print(f"\n===== {dataset}")
            print("              " + "".join(f"{'test ' + t:>18s}" for t in LEVELS))
            for tr in LEVELS:
                cells = []
                for te in LEVELS:
                    c = g[(g.train == tr) & (g.test == te)]
                    cells.append("             n/a" if c.empty else
                                 f"  {c[metric].mean():.3f} +/- {c[metric].std():.3f}")
                print(f"  train {tr:6s}" + "".join(cells))
        print()


if __name__ == "__main__":
    main()
