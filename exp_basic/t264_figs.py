#!/usr/bin/env python
"""Phase 2.6 figures and the main-text table 2 skeleton.

  fig_ablation_ladder      [main]  where the gain actually comes from
  fig_alpha_sensitivity    [main]  the weight is a plateau, not a knife edge
  fig_fusion_strata        [main]  BM25 and structure are complementary signals
  ablation_ladder.tex      [main]  table 2 skeleton, one row per rung

Reads only reports/phase2_6/*.csv. Skips any figure whose input is absent.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hyem.naming import SYSTEM_NAME, display_method

OUT = Path("CAST_ROOT/reports/phase2_6")
DS = ["hpo", "do", "go"]
DSNAME = {"hpo": "HPO", "do": "DO", "go": "GO"}
plt.rcParams.update({"font.size": 8, "figure.dpi": 200, "savefig.bbox": "tight"})


def save(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}")
    plt.close(fig)
    print(f"[fig  ] {stem}")


# --------------------------------------------------------------------------- #
def fig_ladder():
    f = OUT / "ablation_ladder.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    rungs = ["euclid_text", "quam_no_gate", "gate", "gate_recalibrated",
             "alpha_const", "feasible_two_level", "oracle_two_level"]
    short = ["dense\ntext", "structure\nonly", "gate\n(R0, α≈.89)",
             "gate\nrecalibrated", "constant\nα*", "query-\nadaptive", "oracle\n(ceiling)"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=False)
    for ax, ds in zip(axes, DS):
        g = d[(d.section == "level") & (d.query_set == "inductive_eval")
              & (d.protocol == "inductive") & (d.layer == "ALL")
              & (d.metric == "QH_parent_hits10") & (d.dataset == ds)].set_index("system")
        if g.empty:
            continue
        y = [g.loc[r, "value"] for r in rungs]
        lo = [g.loc[r, "lo"] for r in rungs]
        hi = [g.loc[r, "hi"] for r in rungs]
        x = np.arange(len(rungs))
        col = ["0.55", "0.55", "0.55", "#c1440e", "#c1440e", "#c1440e", "0.75"]
        ax.bar(x, y, color=col, width=0.68)
        ax.errorbar(x, y, yerr=[np.array(y) - lo, np.array(hi) - np.array(y)],
                    fmt="none", ecolor="k", elinewidth=0.7, capsize=1.6)
        ax.axhline(g.loc["euclid_text", "value"], color="k", ls=":", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(short, rotation=90, fontsize=5.6)
        ax.set_title(f"{DSNAME[ds]} (full scale, inductive)", fontsize=8)
        ax.set_ylim(0, max(hi) * 1.18)
        # annotate the one step that matters
        ax.annotate("", xy=(3, y[3]), xytext=(2, y[2]),
                    arrowprops=dict(arrowstyle="->", color="#c1440e", lw=1.1))
        ax.text(2.46, y[3] * 1.02, f"+{y[3] - y[2]:.3f}", fontsize=6.5,
                color="#c1440e", ha="right", va="bottom")
    axes[0].set_ylabel("Q-H parent Hits@10")
    fig.suptitle(f"{SYSTEM_NAME}: the whole gain is one recalibration step "
                 f"(5 seeds, pooled bootstrap 95% CI)", fontsize=8.5, y=1.04)
    save(fig, "fig_ablation_ladder")


def fig_alpha():
    f = OUT / "alpha_sensitivity.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2), sharex=True)
    for ax, ds in zip(axes, DS):
        for proto, c, m in (("inductive", "#1b4965", "o"), ("full", "#c1440e", "s")):
            g = d[(d.dataset == ds) & (d.protocol == proto)].sort_values("alpha")
            if g.empty:
                continue
            ax.plot(g.alpha, g.test_hits10, c=c, marker=m, ms=2.6, lw=1.1, label=proto)
            ax.fill_between(g.alpha, g.lo, g.hi, color=c, alpha=0.16, lw=0)
            b = g.iloc[0]
            ax.axvspan(b.band80_lo, b.band80_hi, color=c, alpha=0.07, lw=0)
        ax.axvline(0.4, color="k", ls="--", lw=0.8)
        ax.annotate("published α = 0.4", xy=(0.4, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(2, -8), textcoords="offset points", fontsize=5.8, ha="left",
                    va="top")
        ax.set_title(DSNAME[ds], fontsize=8)
        ax.set_xlabel("mixing weight α (structure)")
    axes[0].set_ylabel("Q-H parent Hits@10 (test)")
    axes[0].legend(fontsize=6, frameon=False, loc="lower left")
    fig.suptitle("Test-side weight sensitivity: a plateau, not a knife edge "
                 "(shaded band = ≥80% of the peak gain over α=0)", fontsize=8.5, y=1.06)
    save(fig, "fig_alpha_sensitivity")


def fig_fusion():
    f = OUT / "fusion_control.csv"
    if not f.exists():
        print("[skip ] fig_fusion_strata: fusion_control.csv not written yet")
        return
    d = pd.read_csv(f)
    sysord = ["euclid_text", "bm25", "bm25_dense_const", "alpha_const", "triple_const"]
    cols = {"euclid_text": "0.62", "bm25": "0.38", "bm25_dense_const": "#3c7a89",
            "alpha_const": "#c1440e", "triple_const": "#7b2d26"}
    layers = ["ALL", "L-sub", "L-part", "L-zero"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    for ax, ds in zip(axes, DS):
        g = d[(d.section == "level") & (d.query_set == "inductive_eval")
              & (d.protocol == "inductive") & (d.dataset == ds)]
        if g.empty:
            continue
        w = 0.16
        for j, s in enumerate(sysord):
            v = [g[(g.layer == L) & (g.system == s)]["value"].values for L in layers]
            v = [float(x[0]) if len(x) else np.nan for x in v]
            ax.bar(np.arange(len(layers)) + (j - 2) * w, v, width=w, color=cols[s],
                   label=display_method(s) if ds == "hpo" else None)
        ax.set_xticks(np.arange(len(layers)))
        ax.set_xticklabels(layers, fontsize=7)
        ax.set_title(DSNAME[ds], fontsize=8)
    axes[0].set_ylabel("Q-H parent Hits@10")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.4, frameon=False, ncol=5, loc="lower center",
               bbox_to_anchor=(0.5, -0.11))
    fig.suptitle("BM25 and the structure branch are complementary second signals "
                 "(full scale, inductive, 5 seeds, adaptive strata)", fontsize=8.5, y=1.02)
    save(fig, "fig_fusion_strata")


def table_ladder():
    f = OUT / "ablation_ladder.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    rungs = ["euclid_text", "quam_no_gate", "gate", "gate_recalibrated",
             "alpha_const", "feasible_two_level", "oracle_two_level"]
    lines = [r"% Phase 2.6 T2.6.3 -- main-text Table 2 skeleton. Generated, do not hand-edit.",
             r"\begin{tabular}{l" + "rrr" * 3 + "}", r"\toprule",
             r"& \multicolumn{3}{c}{HPO} & \multicolumn{3}{c}{DO} & \multicolumn{3}{c}{GO} \\",
             r"System & H@5 & H@10 & MRR & H@5 & H@10 & MRR & H@5 & H@10 & MRR \\", r"\midrule"]
    for r in rungs:
        cells = []
        for ds in DS:
            for met in ("QH_parent_hits5", "QH_parent_hits10", "QH_parent_mrr"):
                g = d[(d.section == "level") & (d.query_set == "inductive_eval")
                      & (d.protocol == "inductive") & (d.layer == "ALL")
                      & (d.metric == met) & (d.dataset == ds) & (d.system == r)]
                cells.append(f"{float(g['value'].iloc[0]):.3f}" if len(g) else "--")
        lines.append(f"{display_method(r)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "ablation_ladder.tex").write_text("\n".join(lines) + "\n")
    print("[write] ablation_ladder.tex")


if __name__ == "__main__":
    fig_ladder()
    fig_alpha()
    fig_fusion()
    table_ladder()
