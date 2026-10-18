#!/usr/bin/env python3
"""Heatmaps for the CD-HIT level results, in Dukka's layout.

Rows are the level the model was TRAINED on, columns the level it was TESTED on.
Low is first on both axes, matching his figure.

Reads data_cdhit/level_matrix_results.csv (and the _ambpos variant if present) and writes,
for each metric and each ambiguous policy:
    <dataset>_<metric>_<policy>.png   one 2x2, his exact framing
    ALL_<metric>_<policy>.png         the three datasets side by side
"""
import argparse
import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")          # no display on a compute node
import matplotlib.pyplot as plt

LEVELS = ["low", "high"]       # Low first, as in his figure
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
    ax.set_xlabel("Testing data")
    if ylabel:
        ax.set_ylabel("Training data")
    ax.set_title(title, fontsize=11)

    for edge in (-0.5, 0.5, 1.5):          # red cell borders, as in his figure
        ax.axhline(edge, color="red", lw=1.5)
        ax.axvline(edge, color="red", lw=1.5)
    for s in ax.spines.values():
        s.set_visible(False)

    span = (vmax - vmin) or 1.0
    for i in range(len(rows)):
        for j in range(len(cols)):
            m, s = mean.values[i, j], std.values[i, j]
            if np.isnan(m):
                continue
            colour = "white" if (m - vmin) / span > 0.55 else "black"
            label = f"{m:.3f}" + (f"\n±{s:.3f}" if not np.isnan(s) else "")
            ax.text(j, i, label, ha="center", va="center", color=colour, fontsize=12)
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="+",
                    default=["data_cdhit/level_matrix_results.csv",
                             "data_cdhit/level_matrix_results_ambpos.csv"])
    ap.add_argument("--metrics", nargs="+", default=["MCC", "AUROC"])
    ap.add_argument("--out_dir", default="data_cdhit/figures")
    ap.add_argument("--cmap", default="viridis_r",
                    help="viridis_r puts low scores at the bright end, matching his figure")
    args = ap.parse_args()

    frames = [pd.read_csv(p) for p in args.results if os.path.exists(p)]
    if not frames:
        raise SystemExit(f"none of these exist: {args.results}")
    res = pd.concat(frames, ignore_index=True)
    os.makedirs(args.out_dir, exist_ok=True)
    n_runs = res.run.nunique()

    for metric in args.metrics:
        # one colour scale per metric, shared across every panel, so they are comparable
        cell = res.groupby(["dataset", "ambiguous", "train", "test"])[metric].mean()
        vmin, vmax = float(cell.min()), float(cell.max())
        pad = 0.05 * (vmax - vmin or 1.0)
        vmin, vmax = vmin - pad, vmax + pad

        for policy in sorted(res.ambiguous.unique()):
            sub = res[res.ambiguous == policy]
            datasets = [d for d in ("PXD", "MSV7", "MSV8", "Merged") if d in set(sub.dataset)]
            tag = f"amb{policy}"

            for ds in datasets:          # single panels, his exact framing
                fig, ax = plt.subplots(figsize=(4.6, 4.4))
                panel(ax, sub[sub.dataset == ds], metric,
                      f"{NICE.get(ds, ds)} — {metric} (mean ± std over {n_runs} runs)",
                      vmin, vmax, args.cmap)
                path = f"{args.out_dir}/{NICE.get(ds, ds)}_{metric}_{tag}.png"
                fig.savefig(path, dpi=200, bbox_inches="tight")
                plt.close(fig)
                print(f"wrote {path}")

            fig, axes = plt.subplots(1, len(datasets), figsize=(4.3 * len(datasets), 4.2),
                                     squeeze=False)
            im = None
            for i, (ax, ds) in enumerate(zip(axes[0], datasets)):
                im = panel(ax, sub[sub.dataset == ds], metric,
                           f"{NICE.get(ds, ds)} — {metric}", vmin, vmax, args.cmap,
                           ylabel=(i == 0))
            fig.suptitle(f"{metric} (mean ± std over {n_runs} runs) — "
                         f"ambiguous sites {'dropped' if policy == 'drop' else 'counted positive'}",
                         fontsize=13)
            fig.subplots_adjust(wspace=0.35)
            fig.colorbar(im, ax=axes[0].tolist(), shrink=0.75, label=metric)
            path = f"{args.out_dir}/ALL_{metric}_{tag}.png"
            fig.savefig(path, dpi=200, bbox_inches="tight")
            plt.close(fig)
            print(f"wrote {path}")

    # text version, with the test-set positive rate beside each column
    for metric in args.metrics:
        print(f"\n########  {metric}  (mean ± std over {n_runs} runs)")
        for (ds, policy), g in res.groupby(["dataset", "ambiguous"]):
            print(f"\n===== {ds}   ambiguous {policy}")
            print("              " + "".join(f"{'test ' + t:>18s}" for t in LEVELS))
            for tr in LEVELS:
                cells = []
                for te in LEVELS:
                    c = g[(g.train == tr) & (g.test == te)]
                    cells.append("             n/a" if c.empty else
                                 f"  {c[metric].mean():.3f} ± {c[metric].std():.3f}")
                print(f"  train {tr:6s}" + "".join(cells))
            rate = g.groupby("test").chance_AUPRC.mean()
            print("  test-set positive rate: " +
                  "   ".join(f"{t} {v:.0%}" for t, v in rate.items()))


if __name__ == "__main__":
    main()
