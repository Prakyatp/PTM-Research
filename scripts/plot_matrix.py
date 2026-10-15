#!/usr/bin/env python3
"""Draw the level cross-testing heatmaps from outputs/level_matrix_results.csv.

One 2x2 per dataset per High variant, laid out like the figure Dukka sent: rows are the
training level, columns are the testing level, each cell annotated "mean +/- std" over the runs.

Also writes a plain-text summary table, which is usually what you actually paste into a message.
"""
import argparse
import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")           # no display on a compute node
import matplotlib.pyplot as plt

LEVEL_ORDER = ["low", "high"]


def one_matrix(ax, g, metric, title):
    mean = g.pivot_table(index="train", columns="test", values=metric, aggfunc="mean")
    std = g.pivot_table(index="train", columns="test", values=metric, aggfunc="std")
    rows = [l for l in LEVEL_ORDER if l in mean.index]
    cols = [l for l in LEVEL_ORDER if l in mean.columns]
    mean, std = mean.loc[rows, cols], std.loc[rows, cols]

    im = ax.imshow(mean.values, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)), [c.capitalize() for c in cols])
    ax.set_yticks(range(len(rows)), [r.capitalize() for r in rows])
    ax.set_xlabel("Testing data")
    ax.set_ylabel("Training data")
    ax.set_title(title, fontsize=10)
    for i in range(len(rows)):
        for j in range(len(cols)):
            m, s = mean.values[i, j], std.values[i, j]
            if np.isnan(m):
                continue
            # dark text on the light end of viridis, light text on the dark end
            colour = "white" if m < 0.55 else "black"
            label = f"{m:.3f}" + (f"\n±{s:.3f}" if not np.isnan(s) else "")
            ax.text(j, i, label, ha="center", va="center", color=colour, fontsize=11)
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="outputs/level_matrix_results.csv")
    ap.add_argument("--metric", default="MCC", help="MCC, AUROC, AUPRC, MCC ...")
    ap.add_argument("--model", default="MLP-esm")
    ap.add_argument("--out_dir", default="outputs/figures")
    args = ap.parse_args()

    res = pd.read_csv(args.results)
    res = res[res.model == args.model]
    if res.empty:
        raise SystemExit(f"no rows with model=={args.model!r} in {args.results}")
    os.makedirs(args.out_dir, exist_ok=True)

    groups = sorted(res.groupby(["dataset", "high_variant"]).groups)
    ncol = min(3, len(groups))
    nrow = int(np.ceil(len(groups) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 4.0 * nrow), squeeze=False)
    im = None
    for ax, (ds, hv) in zip(axes.ravel(), groups):
        g = res[(res.dataset == ds) & (res.high_variant == hv)]
        im = one_matrix(ax, g, args.metric, f"{ds} — High {hv}")
    for ax in axes.ravel()[len(groups):]:
        ax.axis("off")
    fig.suptitle(f"{args.metric} — {args.model} "
                 f"(mean ± std over {res.run.nunique()} runs)", fontsize=12)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label=args.metric)
    path = f"{args.out_dir}/level_matrices_{args.metric}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"wrote {path}")

    # Text version -- this is what gets pasted into an email or a message.
    print(f"\n{args.metric}, {args.model}, mean ± std over runs\n")
    full = pd.read_csv(args.results)
    for (ds, hv), g in res.groupby(["dataset", "high_variant"]):
        print(f"===== {ds}  High variant {hv}")
        for tr in LEVEL_ORDER:
            parts = []
            for te in LEVEL_ORDER:
                c = g[(g.train == tr) & (g.test == te)]
                if c.empty:
                    continue
                parts.append(f"{tr}->{te}: {c[args.metric].mean():.3f} ± {c[args.metric].std():.3f}")
            if parts:
                print("   " + "   ".join(parts))
        # the two things that stop a cell being over-read
        fl = full[(full.dataset == ds) & (full.high_variant == hv) & (full.model == "flags-only")]
        if not fl.empty:
            s = "   ".join(f"{tr}->{te}: {fl[(fl.train==tr)&(fl.test==te)][args.metric].mean():.3f}"
                           for tr in LEVEL_ORDER for te in LEVEL_ORDER
                           if not fl[(fl.train == tr) & (fl.test == te)].empty)
            print(f"   flags-only baseline   {s}")
        ch = g.groupby("test").chance_AUPRC.mean()
        print(f"   test-set positive rate  " +
              "   ".join(f"{t}: {v:.2f}" for t, v in ch.items()) + "\n")


if __name__ == "__main__":
    main()
