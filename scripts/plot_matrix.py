#!/usr/bin/env python3
"""Draw the level cross-testing heatmaps in Dukka's layout.

One 2x2 per dataset: rows are the training level, columns the testing level, each cell
annotated "mean" over "+/- std". Low is the first row and the first column, matching the
figure he sent.

Writes, for each metric and each High variant, a figure with one panel per dataset:
    outputs/figures/level_matrices_{METRIC}_high{A,B}.png
and prints a text summary with the flags-only baseline and the test-set positive rates.
"""
import argparse
import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")           # no display on a compute node
import matplotlib.pyplot as plt

LEVEL_ORDER = ["low", "high"]   # Low first, as in his figure
GRID_COLOUR = "red"


def panel(ax, g, metric, title, vmin, vmax, cmap, ylabel=True):
    mean = g.pivot_table(index="train", columns="test", values=metric, aggfunc="mean")
    std = g.pivot_table(index="train", columns="test", values=metric, aggfunc="std")
    rows = [l for l in LEVEL_ORDER if l in mean.index]
    cols = [l for l in LEVEL_ORDER if l in mean.columns]
    mean, std = mean.loc[rows, cols], std.loc[rows, cols]

    im = ax.imshow(mean.values, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(cols)), [c.capitalize() for c in cols])
    ax.set_yticks(range(len(rows)), [r.capitalize() for r in rows])
    ax.set_xlabel("Testing data")
    if ylabel:                       # only the leftmost panel, else labels collide
        ax.set_ylabel("Training data")
    ax.set_title(title, fontsize=11)

    # red cell borders, as in the original figure
    for edge in (-0.5, 0.5, 1.5):
        ax.axhline(edge, color=GRID_COLOUR, lw=1.5)
        ax.axvline(edge, color=GRID_COLOUR, lw=1.5)
    for s in ax.spines.values():
        s.set_visible(False)

    span = (vmax - vmin) or 1.0
    for i in range(len(rows)):
        for j in range(len(cols)):
            m, s = mean.values[i, j], std.values[i, j]
            if np.isnan(m):
                continue
            # keep the label readable at both ends of the colour ramp
            colour = "white" if (m - vmin) / span > 0.55 else "black"
            label = f"{m:.3f}" + (f"\n±{s:.3f}" if not np.isnan(s) else "")
            ax.text(j, i, label, ha="center", va="center", color=colour, fontsize=12)
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="outputs/level_matrix_results.csv")
    ap.add_argument("--metrics", nargs="+", default=["MCC", "AUROC"])
    ap.add_argument("--model", default="MLP-esm")
    ap.add_argument("--out_dir", default="outputs/figures")
    ap.add_argument("--cmap", default="viridis_r",
                    help="viridis_r puts low scores at the bright end, matching his figure")
    ap.add_argument("--fixed_scale", action="store_true",
                    help="use 0-1 instead of autoscaling the colour range to the data")
    ap.add_argument("--names", nargs="*", default=["PXD=PXD57", "MSV7=MSV78", "MSV8=MSV82"],
                    help="display names, e.g. MSV8=MSV82 to match the labels Dukka uses")
    args = ap.parse_args()
    label = dict(n.split("=", 1) for n in args.names)

    full = pd.read_csv(args.results)
    res = full[full.model == args.model]
    if res.empty:
        raise SystemExit(f"no rows with model=={args.model!r} in {args.results}")
    os.makedirs(args.out_dir, exist_ok=True)
    n_runs = res.run.nunique()
    datasets = [d for d in ("PXD", "MSV7", "MSV8") if d in set(res.dataset)]

    for metric in args.metrics:
        if args.fixed_scale:
            vmin, vmax = (0.0, 1.0)
        else:
            cell = res.groupby(["dataset", "high_variant", "train", "test"])[metric].mean()
            vmin, vmax = float(cell.min()), float(cell.max())
            pad = 0.05 * (vmax - vmin or 1.0)
            vmin, vmax = vmin - pad, vmax + pad

        for hv in sorted(res.high_variant.unique()):
            sub = res[res.high_variant == hv]
            present = [d for d in datasets if d in set(sub.dataset)]
            if not present:
                continue
            # one figure per dataset, in exactly the framing Dukka's screenshot uses
            for ds in present:
                fig, ax = plt.subplots(figsize=(4.6, 4.4))
                panel(ax, sub[sub.dataset == ds], metric,
                      f"{label.get(ds, ds)} — {metric} (mean ± std over {n_runs} runs)",
                      vmin, vmax, args.cmap)
                path = f"{args.out_dir}/{label.get(ds, ds)}_{metric}_high{hv}.png"
                fig.savefig(path, dpi=200, bbox_inches="tight")
                plt.close(fig)
                print(f"wrote {path}")

            # and the three side by side, for comparing datasets at a glance
            fig, axes = plt.subplots(1, len(present), figsize=(4.3 * len(present), 4.2),
                                     squeeze=False)
            im = None
            for i, (ax, ds) in enumerate(zip(axes[0], present)):
                im = panel(ax, sub[sub.dataset == ds], metric,
                           f"{label.get(ds, ds)} — {metric}", vmin, vmax, args.cmap,
                           ylabel=(i == 0))
            fig.suptitle(f"{metric} (mean ± std over {n_runs} runs) — High variant {hv}",
                         fontsize=13)
            fig.subplots_adjust(wspace=0.35)
            fig.colorbar(im, ax=axes[0].tolist(), shrink=0.75, label=metric)
            path = f"{args.out_dir}/ALL_{metric}_high{hv}.png"
            fig.savefig(path, dpi=200, bbox_inches="tight")
            plt.close(fig)
            print(f"wrote {path}")

    # ---- text summary, which is what usually gets pasted into a message -------------------
    for metric in args.metrics:
        print(f"\n################  {metric}  ({args.model}, mean ± std over {n_runs} runs)")
        for (ds, hv), g in res.groupby(["dataset", "high_variant"]):
            print(f"\n===== {ds}  High variant {hv}")
            hdr = "            " + "".join(f"{('test ' + t):>18s}" for t in LEVEL_ORDER)
            print(hdr)
            for tr in LEVEL_ORDER:
                cells = []
                for te in LEVEL_ORDER:
                    c = g[(g.train == tr) & (g.test == te)]
                    cells.append("              n/a" if c.empty else
                                 f"  {c[metric].mean():.3f} ± {c[metric].std():.3f}")
                print(f"  train {tr:5s}" + "".join(cells))
            fl = full[(full.dataset == ds) & (full.high_variant == hv) &
                      (full.model == "flags-only")]
            if not fl.empty:
                parts = []
                for tr in LEVEL_ORDER:
                    for te in LEVEL_ORDER:
                        c = fl[(fl.train == tr) & (fl.test == te)]
                        if not c.empty:
                            parts.append(f"{tr}->{te} {c[metric].mean():.3f}")
                print("  flags-only baseline:  " + "   ".join(parts))
            ch = g.groupby("test").chance_AUPRC.mean()
            print("  test-set positive rate: " +
                  "   ".join(f"{t} {v:.2f}" for t, v in ch.items()))


if __name__ == "__main__":
    main()
