#!/usr/bin/env python
"""T2.5.5 figure [main text]: the capacity threshold tracks the text baseline.

Replaces R0's "dataset-independent d* = 128". Reads
reports/phase2_5/go_capacity_threshold.csv (written by t255_go_capacity.py).

  fig_threshold_vs_baseline  [main]
    left   L-zero margin (structural branch - text index) against d, one line
           per (ontology, scale). The zero line is the text baseline; the
           threshold is where a line first rises above it.
    right  the same information as one point per (ontology, scale): x = how
           high the text index itself sits on L-zero, y = that threshold. Six
           points, so the panel is annotated with the ordering and the exact
           permutation p for monotonicity, NOT with a fitted law.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC = Path("CAST_ROOT/reports/phase2_5/go_capacity_threshold.csv")
OUT = Path("CAST_ROOT/reports/phase2_5")
RID = "adaptive@0.02"
SYSTEM = "margin_lorentz-euclid_text"
SYSTEM2 = "margin_euclid-euclid_text"
DIMS = [32, 64, 128, 256]
COLOR = {"hpo": "#1f77b4", "do": "#d62728", "go": "#2ca02c"}
NAME = {"hpo": "HPO", "do": "DO", "go": "GO"}
STYLE = {"full": ("-", "o", "full"), "5k": ("--", "o", "none")}

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}")
    plt.close(fig)
    print(f"wrote {OUT/stem}.pdf / .png")


def main() -> None:
    df = pd.read_csv(SRC)
    agg = df[(df.section == "margin_agg") & (df.rule_id == RID)]
    thr = df[(df.section == "threshold") & (df.rule_id == RID)]
    rel = df[(df.section == "relation") & (df.rule_id == RID)]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))

    # ---- left: margin vs d --------------------------------------------------
    ax = axes[0]
    ax.axhline(0.0, color="0.35", lw=1.0, ls=":", zorder=1)
    for ds in ["hpo", "do", "go"]:
        for scale in ["full", "5k"]:
            g = agg[(agg.ontology == ds) & (agg.scale == scale)
                    & (agg.system == SYSTEM)].sort_values("dim")
            if not len(g):
                continue
            ls, mk, fill = STYLE[scale]
            ax.errorbar(g["dim"], g["mean"],
                        yerr=[g["mean"] - g["lo"], g["hi"] - g["mean"]],
                        color=COLOR[ds], ls=ls, marker=mk, ms=3.5, lw=1.2,
                        capsize=1.8, elinewidth=0.7, fillstyle=fill,
                        label=f"{NAME[ds]} {'full' if scale=='full' else '5k'}")
    ax.set_xscale("log", base=2)
    ax.set_xticks(DIMS)
    ax.set_xticklabels([str(d) for d in DIMS])
    ax.set_xlabel("structural dimension $d$")
    ax.set_ylabel("L-zero margin over text index\n(Q-H Parent Hits@10)")
    ax.set_title("(a) where the structural branch clears the baseline")
    ax.legend(ncol=2, frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)

    # ---- right: threshold vs baseline height --------------------------------
    ax = axes[1]
    for sysname, mk, lab in ((SYSTEM, "o", "hyperbolic"),
                             (SYSTEM2, "s", "Euclidean twin")):
        t = thr[thr.system == sysname].dropna(subset=["baseline_lzero", "d_min_point"])
        for _, r in t.iterrows():
            ax.scatter(r["baseline_lzero"], r["d_min_point"], s=34, marker=mk,
                       facecolor=COLOR[r["ontology"]] if r["scale"] == "full" else "none",
                       edgecolor=COLOR[r["ontology"]], lw=1.2, zorder=3)
        if sysname == SYSTEM:
            # points at the same d collide; alternate the label above/below
            for _, r in t.sort_values("baseline_lzero").iterrows():
                dy = 6 if r["scale"] == "full" else -11
                ax.annotate(f"{NAME[r['ontology']]} {'full' if r['scale']=='full' else '5k'}",
                            (r["baseline_lzero"], r["d_min_point"]),
                            textcoords="offset points", xytext=(-2, dy), fontsize=6.2,
                            ha="center", color=COLOR[r["ontology"]])
    ax.set_yscale("log", base=2)
    ax.set_yticks(DIMS)
    ax.set_yticklabels([str(d) for d in DIMS])
    ax.set_ylim(24, 420)
    ax.set_xlim(0.03, 0.33)
    ax.set_xlabel("text index's own L-zero Hits@10 (how high the bar is)")
    ax.set_ylabel("minimum $d$ that clears it")
    ax.set_title("(b) the threshold is a property of the baseline")
    ax.spines[["top", "right"]].set_visible(False)

    r = rel[(rel.system == SYSTEM) & (rel.threshold_kind == "d_min_point")]
    if len(r):
        rr = r.iloc[0]
        ax.text(0.96, 0.42,
                f"n={int(rr['n'])} points  Spearman $\\rho$={rr['spearman_rho']:.2f}\n"
                f"exact permutation p={rr['permutation_p']:.3f}\n"
                "monotone ordering only; no law fitted",
                transform=ax.transAxes, ha="right", va="top", fontsize=6.0,
                color="0.25")
    h = [plt.Line2D([], [], ls="none", marker="o", mfc="0.3", mec="0.3", ms=5,
                    label="full ontology"),
         plt.Line2D([], [], ls="none", marker="o", mfc="none", mec="0.3", ms=5,
                    label="5k subset"),
         plt.Line2D([], [], ls="none", marker="s", mfc="none", mec="0.3", ms=5,
                    label="Euclidean twin")]
    ax.legend(handles=h, frameon=False, loc="upper left", fontsize=6.2)

    fig.tight_layout()
    save(fig, "fig_threshold_vs_baseline")


if __name__ == "__main__":
    main()
