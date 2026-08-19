#!/usr/bin/env python
"""T2.1 figure: Q-H Parent Hits@10 vs embedding dimension, per geometry.

Reads only data_R1/geomctl/geometry_control.csv; writes PDF+PNG into
reports/phase2/. One panel per dataset, one line per geometry, with the text
baseline (euclid_text, no structural embedding) as a horizontal reference.

Solid = hyem_no_gate, the PURE structural branch, which is what the geometry
control is actually about. Dashed = hyem_soft, the routed system whose number
proposition P quotes. Shaded bands are percentile bootstrap 95% CIs.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC = Path("data_R1/geomctl/geometry_control.csv")
OUT = Path("../reports/phase2")
DIMS = [32, 64, 128, 256]
DATASETS = [("hpo", "HPO-5k"), ("do", "DO-5k")]
GEOM = [("lorentz", "hyperbolic (Lorentz)", "#1f77b4", "o"),
        ("euclidean", "Euclidean twin", "#d62728", "s")]

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def series(df, geom, ds, metric, layer="all"):
    d = df[(df.geometry == geom) & (df.dataset == ds) & (df.metric == metric) &
           (df.layer == layer)].sort_values("dim")
    return d["dim"].values, d["mean"].values, d["lo"].values, d["hi"].values


def main() -> None:
    df = pd.read_csv(SRC)
    out = Path(__file__).resolve().parents[2] / "reports" / "phase2"
    out.mkdir(parents=True, exist_ok=True)

    for layer, stem in [("all", "fig_geometry_control"),
                        ("L-zero", "fig_geometry_control_lzero")]:
        fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7), sharey=True)
        for ax, (ds, title) in zip(axes, DATASETS):
            for geom, label, color, marker in GEOM:
                x, m, lo, hi = series(df, geom, ds, "hyem_no_gate/QH_parent_hits10", layer)
                ax.plot(x, m, "-", color=color, marker=marker, ms=3.5, lw=1.4,
                        label=f"{label} (pure branch)")
                ax.fill_between(x, lo, hi, color=color, alpha=0.14, lw=0)
                x, m, lo, hi = series(df, geom, ds, "hyem_soft/QH_parent_hits10", layer)
                ax.plot(x, m, "--", color=color, marker=marker, ms=3, lw=1.1, alpha=0.75,
                        label=f"{label} (routed system)")

            b = df[(df.geometry == "text_baseline") & (df.dataset == ds) & (df.layer == layer) &
                   (df.metric == "euclid_text/QH_parent_hits10")]
            if not b.empty:
                y = float(b["mean"].iloc[0])
                ax.axhline(y, color="0.35", ls=":", lw=1.2)
                ax.text(34, y + 0.012, f"text baseline {y:.3f}", color="0.3", fontsize=6)

            ax.set_xscale("log", base=2)
            ax.set_xticks(DIMS)
            ax.set_xticklabels([str(d) for d in DIMS])
            ax.set_xlabel("embedding dimension $d$")
            ax.set_title(f"{title}  ({layer})")
            ax.grid(alpha=0.25, lw=0.5)
            ax.set_ylim(0, 0.85)
        axes[0].set_ylabel("Q-H Parent Hits@10")
        axes[0].legend(loc="upper left", frameon=False)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{stem}.{ext}")
        plt.close(fig)
        print(f"wrote {out/stem}.pdf/.png")


if __name__ == "__main__":
    main()
