#!/usr/bin/env python
"""T2.15 figure: 5k (BFS prefix) vs full ontology, one encoder throughout.

Reads reports/phase2/fullscale_results.csv (per-seed, per-cell) and draws
Q-H Parent Hits@10 on the `inductive_eval` query set for the pure-structure
branch `hyem_no_gate`, plus the `euclid_text` yardstick as a dashed line.

Layout: 2 rows (HPO, DO) x 3 cols (full, edge_holdout, inductive).
x = embedding dim; four series = {5k, full} x {lorentz, euclidean}.
Points are the mean over 3 seeds; error bars are +- 1 std over seeds.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROTOCOLS = ["full", "edge_holdout", "inductive"]
DATASETS = [("hpo", "HPO"), ("do", "DO")]
SERIES = [("5k", "lorentz", "#1f77b4", "o", "-"),
          ("5k", "euclidean", "#1f77b4", "s", "--"),
          ("full", "lorentz", "#d62728", "o", "-"),
          ("full", "euclidean", "#d62728", "s", "--")]
DIMS = [32, 256]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="CAST_ROOT/reports/phase2/fullscale_results.csv")
    ap.add_argument("--out", default="CAST_ROOT/reports/phase2/T215_fullscale")
    ap.add_argument("--metric", default="QH_parent_hits10")
    ap.add_argument("--method", default="hyem_no_gate")
    args = ap.parse_args()

    df = pd.read_csv(args.results)
    df = df[(df.metric == args.metric) & (df.query_set == "inductive_eval")
            & (df.layer == "all") & (df.dim.isin(DIMS))]

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.6), sharey="row")
    for i, (ds, dsname) in enumerate(DATASETS):
        for j, proto in enumerate(PROTOCOLS):
            ax = axes[i, j]
            for scale, geom, color, mk, ls in SERIES:
                sub = df[(df.dataset == ds) & (df.scale == scale) & (df.geometry == geom)
                         & (df.protocol == proto) & (df.method == args.method)]
                if sub.empty:
                    continue
                g = sub.groupby("dim")["mean"].agg(["mean", "std", "size"]).reindex(DIMS)
                x = np.arange(len(DIMS))
                ax.errorbar(x, g["mean"], yerr=g["std"].fillna(0), color=color, ls=ls,
                            marker=mk, capsize=3, lw=1.6, ms=6,
                            label=f"{scale} · {geom}")
            # euclid_text yardstick (no graph supervision at all)
            for scale, col in (("5k", "#1f77b4"), ("full", "#d62728")):
                sub = df[(df.dataset == ds) & (df.scale == scale) & (df.protocol == proto)
                         & (df.method == "euclid_text") & (df.geometry == "lorentz")]
                if sub.empty:
                    continue
                y = sub["mean"].mean()
                ax.axhline(y, color=col, ls=":", lw=1.2, alpha=0.75)
                ax.text(0.02, y, f"euclid_text ({scale})", color=col, fontsize=7,
                        va="bottom", ha="left", transform=ax.get_yaxis_transform())
            ax.set_xticks(np.arange(len(DIMS)))
            ax.set_xticklabels([f"d={d}" for d in DIMS])
            ax.grid(alpha=0.25, lw=0.6)
            if i == 0:
                ax.set_title(proto, fontsize=11)
            if j == 0:
                ax.set_ylabel(f"{dsname}\nQ-H Parent Hits@10", fontsize=10)
    axes[0, 0].legend(fontsize=8, loc="lower right", framealpha=0.9)
    fig.suptitle("T2.15  5k BFS prefix vs full ontology, single encoder (S-BioBERT)\n"
                 f"method = {args.method}, query set = inductive_eval, mean ± std over 3 seeds",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for ext in ("pdf", "png"):
        p = Path(f"{args.out}.{ext}")
        fig.savefig(p, dpi=200)
        print(f"[write] {p}")


if __name__ == "__main__":
    main()
