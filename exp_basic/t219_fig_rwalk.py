#!/usr/bin/env python
"""T2.19 figure: the three-family capacity curve.

Reads reports/phase2/family_randomwalk.csv (tidy long, one row per seed) and
writes PDF+PNG into reports/phase2/. 2x2 panels = dataset x protocol; one line
per structural-embedding family; the text-only baseline as a horizontal
reference. Points are the mean over the 3 seeds, the band is +/-1 seed std, and
the faint markers are the individual seeds -- with 3 seeds a bootstrap CI over
seed means is not meaningful on its own, so the raw seeds are shown.

Solid lines are the PURE structural branch (`hyem_no_gate`), which is what the
family comparison is about.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC = Path("../reports/phase2/family_randomwalk.csv")
DIMS = [32, 64, 128, 256]
PANELS = [("hpo", "full", "HPO-5k / full"), ("do", "full", "DO-5k / full"),
          ("hpo", "inductive", "HPO-5k / inductive"), ("do", "inductive", "DO-5k / inductive")]
FAMS = [("margin_lorentz", "margin-ranking, hyperbolic", "#1f77b4", "o", "-"),
        ("margin_euclid", "margin-ranking, Euclidean twin", "#d62728", "s", "-"),
        ("rwalk", "random walk + SGNS", "#2ca02c", "^", "-"),
        ("transe_kg", "TransE-style euclid_kg", "#9467bd", "D", "--")]

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def curve(df, fam, ds, proto, metric, layer):
    d = df[(df.family == fam) & (df.dataset == ds) & (df.protocol == proto) &
           (df.metric == metric) & (df.layer == layer)]
    if d.empty:
        return None
    g = d.groupby("dim")["mean"]
    x = np.array(sorted(g.groups))
    m = g.mean().reindex(x).to_numpy()
    s = g.std(ddof=1).reindex(x).to_numpy()
    return x, m, np.nan_to_num(s), d


def make(df, layer, metric, ylab, stem, ymax):
    out = Path(__file__).resolve().parents[2] / "reports" / "phase2"
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.8), sharex=True, sharey=True)
    for ax, (ds, proto, title) in zip(axes.ravel(), PANELS):
        for fam, label, color, marker, ls in FAMS:
            c = curve(df, fam, ds, proto, metric, layer)
            if c is None:
                continue
            x, m, s, d = c
            ax.plot(x, m, ls, color=color, marker=marker, ms=3.5, lw=1.4, label=label)
            ax.fill_between(x, m - s, m + s, color=color, alpha=0.13, lw=0)
            ax.plot(d["dim"], d["mean"], ls="", marker=".", ms=2.2, color=color, alpha=0.5)
        b = df[(df.family == "text_baseline") & (df.dataset == ds) &
               (df.protocol == proto) & (df.layer == layer) & (df.metric == metric)]
        if not b.empty:
            y = float(b["mean"].mean())
            ax.axhline(y, color="0.35", ls=":", lw=1.1)
            ax.text(33, y + 0.012, f"text-only baseline {y:.3f}", color="0.3", fontsize=6)
        ax.set_xscale("log", base=2)
        ax.set_xticks(DIMS); ax.set_xticklabels([str(d) for d in DIMS])
        ax.set_title(title)
        ax.grid(alpha=0.25, lw=0.5)
        ax.set_ylim(0, ymax)
    for ax in axes[1]:
        ax.set_xlabel("embedding dimension $d$")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylab)
    axes[0, 0].legend(loc="upper left", frameon=False)
    fig.suptitle(f"structural branch (hyem_no_gate), layer = {layer};  "
                 f"mean of 3 seeds, band = $\\pm$1 seed std", fontsize=7.5, y=1.0)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{ext}")
    plt.close(fig)
    print(f"wrote {out/stem}.pdf/.png")


def main() -> None:
    df = pd.read_csv(SRC)
    make(df, "all", "hyem_no_gate/QH_parent_hits10",
         "Q-H Parent Hits@10", "fig_family_randomwalk", 0.85)
    make(df, "L-zero", "hyem_no_gate/QH_parent_hits10",
         "Q-H Parent Hits@10", "fig_family_randomwalk_lzero", 0.85)
    make(df, "all", "hyem_no_gate/QH_parent_mrr",
         "Q-H Parent MRR", "fig_family_randomwalk_mrr", 0.6)


if __name__ == "__main__":
    main()
