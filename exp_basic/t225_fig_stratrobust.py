#!/usr/bin/env python
"""T2.25 figure [SM]: does the L-zero claim depend on how L-zero is defined?

Reads reports/phase2/stratification_robustness.csv (t225_stratification_robustness.py).

  fig_stratification_robustness  [SM]  three panels sharing one x axis, the
    stratum definition (`default` = the hand-written HPO-tuned stopword list,
    then the ontology-adaptive rule at four thresholds):
      (a) share of Q-H test queries falling in L-zero, per ontology;
      (b) L-zero margin `hyem_no_gate - euclid_text`;
      (c) L-zero margin `hyem_soft - euclid_text`.
    Panels (b, c) are Q-H Parent Hits@10, full ontology, d=256, `inductive`,
    3 seeds pooled, with paired bootstrap 95% CIs; both geometries are drawn
    (filled = hyperbolic, hollow = Euclidean twin). The claim survives the
    change of definition iff every marker in (b, c) stays above zero.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC = Path("CAST_ROOT/reports/phase2/stratification_robustness.csv")
OUT = Path("CAST_ROOT/reports/phase2")

RULE_ORDER = ["default", "adaptive@0.005", "adaptive@0.01", "adaptive@0.02", "adaptive@0.05"]
RULE_LABEL = ["default\n(hand-tuned)", "adaptive\n0.5%", "adaptive\n1%",
              "adaptive\n2%", "adaptive\n5%"]
DS = [("hpo", "HPO", "#1f77b4", "o"),
      ("do", "DO", "#2ca02c", "s"),
      ("go", "GO", "#d62728", "^")]
METRIC = "QH_parent_hits10"
QSET = "all_qh"

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 6.0, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}")
    plt.close(fig)
    print(f"wrote {OUT/stem}.pdf / .png")


def main() -> None:
    df = pd.read_csv(SRC)
    x = np.arange(len(RULE_ORDER))

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.1))

    # ---------------- (a) L-zero share ------------------------------------- #
    ax = axes[0]
    sh = df[(df.section == "share") & (df.layer == "L-zero") & (df.seed == "pooled")]
    for ds, lab, col, mk in DS:
        s = sh[sh.ontology == ds].set_index("rule_id")
        if s.empty:
            continue
        y = np.array([s.loc[r, "share"] if r in s.index else np.nan for r in RULE_ORDER])
        lo = np.array([s.loc[r, "lo"] if r in s.index else np.nan for r in RULE_ORDER])
        hi = np.array([s.loc[r, "hi"] if r in s.index else np.nan for r in RULE_ORDER])
        ax.errorbar(x, y, yerr=[y - lo, hi - y], color=col, marker=mk, ms=4,
                    lw=1.4, capsize=2, label=lab)
    ax.set_title("(a) L-zero share of Q-H test queries")
    ax.set_ylabel("share")
    ax.set_ylim(0, 0.42)
    ax.legend(frameon=False, loc="lower right")

    # ---------------- (b, c) L-zero margins -------------------------------- #
    hl = df[(df.section == "contrast") & (df.layer == "L-zero") & (df.seed == "pooled")
            & (df.metric == METRIC) & (df.query_set == QSET)]
    for k, (contrast, title) in enumerate(
            [("hyem_no_gate-euclid_text", "(b) L-zero margin: hyem_no_gate - euclid_text"),
             ("hyem_soft-euclid_text", "(c) L-zero margin: hyem_soft - euclid_text")]):
        ax = axes[k + 1]
        ax.axhline(0.0, color="0.35", lw=0.9, ls="--", zorder=0)
        for ds, lab, col, mk in DS:
            for geom, off, fill in (("lorentz", -0.09, True), ("euclidean", 0.09, False)):
                s = hl[(hl.ontology == ds) & (hl.geometry == geom)
                       & (hl.method == contrast)].set_index("rule_id")
                if s.empty:
                    continue
                y = np.array([s.loc[r, "mean"] if r in s.index else np.nan for r in RULE_ORDER])
                lo = np.array([s.loc[r, "lo"] if r in s.index else np.nan for r in RULE_ORDER])
                hi = np.array([s.loc[r, "hi"] if r in s.index else np.nan for r in RULE_ORDER])
                ax.errorbar(x + off, y, yerr=[y - lo, hi - y], color=col, marker=mk,
                            ms=4, lw=1.2, capsize=2, ls="-" if fill else ":",
                            mfc=col if fill else "white",
                            label=f"{lab} {'hyperbolic' if fill else 'Euclid. twin'}")
        ax.set_title(title, fontsize=7.5)
        ax.set_ylabel("Q-H Parent Hits@10 difference")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(RULE_LABEL)
        ax.set_xlabel("stratum definition (stopword rule)")
        ax.grid(alpha=0.25, lw=0.5)
        ax.set_axisbelow(True)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=6, fontsize=6.5,
               loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("[SM] Robustness of the L-zero claim to the stratum definition "
                 "(full ontology, d=256, inductive, 3 seeds pooled; "
                 "filled = hyperbolic, hollow = Euclidean twin)", fontsize=8.5, y=1.03)
    fig.tight_layout()
    save(fig, "fig_stratification_robustness")


if __name__ == "__main__":
    main()
