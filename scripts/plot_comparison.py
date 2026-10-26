#!/usr/bin/env python3
"""Side-by-side heatmaps: original class ratio vs rebalanced to 1:1.

Makes the class-ratio argument visually. For each metric, one figure with the three
datasets as columns and two rows:

    top    original ratios  (Low 19-35:1, High 1.3-6.7:1)
    bottom every set rebalanced to exactly 1:1

MCC moves a lot between the rows; AUROC barely moves. That contrast is the point --
AUROC is immune to class imbalance and MCC is not, so a change that hits one and not
the other is a ratio effect, not a data-quality one.

Both rows share a colour scale so the comparison is honest.

Output: testing/figures/compare_<metric>.png
"""
import argparse
import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LEVELS = ["low", "high"]
NICE = {"PXD": "PXD57", "MSV7": "MSV78", "MSV8": "MSV82", "Merged": "Merged"}


def panel(ax, g, metric, title, vmin, vmax, cmap, ylabel=True):
    mean = g.pivot_table(index="train", columns="test", values=metric, aggfunc="mean")
    std = g.pivot_table(index="train", columns="test", values=metric, aggfunc="std")
    rows = [l for l in LEVELS if l in mean.index]
    cols = [l for l in LEVELS if l in mean.columns]
    mean, std = mean.loc[rows, cols], std.loc[rows, cols]

    im = ax.imshow(mean.values, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(cols)), [c.capitalize() for c in cols])
    ax.set_yticks(range(len(rows)), [r.capitalize() for r in rows])
    ax.set_xlabel("Testing data", fontsize=9)
    if ylabel:
        ax.set_ylabel("Training data", fontsize=9)
    ax.set_title(title, fontsize=10)
    for edge in (-0.5, 0.5, 1.5):
        ax.axhline(edge, color="red", lw=1.4)
        ax.axvline(edge, color="red", lw=1.4)
    for s in ax.spines.values():
        s.set_visible(False)

    span = (vmax - vmin) or 1.0
    for i in range(len(rows)):
        for j in range(len(cols)):
            m, s = mean.values[i, j], std.values[i, j]
            if np.isnan(m):
                continue
            colour = "white" if (m - vmin) / span > 0.55 else "black"
            ax.text(j, i, f"{m:.3f}\n±{s:.3f}", ha="center", va="center",
                    color=colour, fontsize=11)
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--original", default="data_cdhit/level_matrix_results.csv")
    ap.add_argument("--balanced", default="testing/results_balanced.csv")
    ap.add_argument("--metrics", nargs="+", default=["MCC", "AUROC"])
    ap.add_argument("--out_dir", default="testing/figures")
    ap.add_argument("--cmap", default="viridis_r")
    args = ap.parse_args()

    orig = pd.read_csv(args.original)
    bal = pd.read_csv(args.balanced)
    os.makedirs(args.out_dir, exist_ok=True)
    datasets = [d for d in ("PXD", "MSV7", "MSV8") if d in set(orig.dataset)]

    for metric in args.metrics:
        # one scale across BOTH rows, otherwise the comparison lies
        cells = pd.concat([
            orig.groupby(["dataset", "train", "test"])[metric].mean(),
            bal.groupby(["dataset", "train", "test"])[metric].mean()])
        vmin, vmax = float(cells.min()), float(cells.max())
        pad = 0.05 * (vmax - vmin or 1.0)
        vmin, vmax = vmin - pad, vmax + pad

        fig, axes = plt.subplots(2, len(datasets),
                                 figsize=(4.1 * len(datasets), 8.4), squeeze=False)
        im = None
        for row, (source, label) in enumerate([(orig, "original ratio"),
                                               (bal, "rebalanced to 1:1")]):
            for col, ds in enumerate(datasets):
                im = panel(axes[row][col], source[source.dataset == ds], metric,
                           f"{NICE.get(ds, ds)} — {label}", vmin, vmax, args.cmap,
                           ylabel=(col == 0))
        fig.suptitle(f"{metric}: original class ratio (top) vs rebalanced to 1:1 (bottom)",
                     fontsize=13, y=0.98)
        fig.subplots_adjust(wspace=0.35, hspace=0.30)
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label=metric)
        path = f"{args.out_dir}/compare_{metric}.png"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {path}")

    # the numeric version of the same argument
    print("\nhow much each cell moved when the ratio was fixed\n")
    print(f"{'dataset':8s} {'cell':14s} " + "".join(f"{m+' orig':>12s}{m+' bal':>11s}{'delta':>9s}"
                                                    for m in args.metrics))
    for ds in datasets:
        for tr in LEVELS:
            for te in LEVELS:
                parts = []
                for metric in args.metrics:
                    o = orig[(orig.dataset == ds) & (orig.train == tr) & (orig.test == te)][metric].mean()
                    b = bal[(bal.dataset == ds) & (bal.train == tr) & (bal.test == te)][metric].mean()
                    parts.append(f"{o:12.3f}{b:11.3f}{b-o:+9.3f}")
                print(f"{ds:8s} {tr+'->'+te:14s} " + "".join(parts))
    print("\nMCC shifts substantially, AUROC barely moves -- the signature of a class-ratio\n"
          "effect rather than a change in what the model actually learned.")


if __name__ == "__main__":
    main()
