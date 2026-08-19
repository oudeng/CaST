#!/usr/bin/env python
"""Phase 3 -- the two main-text figures.

Fig. 1  CaST architecture. Redrawn from scratch: R0's figure showed two paths
        (tangent-space index + text index); R1 has three signals and a
        calibrated weight, and the hyperbolic-specific parts are gone because
        the recommended configuration uses a Euclidean structural embedding.

Fig. 2  Two panels, per the Phase 3 instruction:
        left  -- test-side weight sensitivity with BOTH working points marked
                 (R0's gate at alpha ~ 0.89, CaST's published alpha* = 0.4);
        right -- the two second signals by lexical stratum: BM25 owns L-sub,
                 the structural branch owns L-zero, and mixing BM25 in on
                 L-zero lands *below* the dense text index.

Writes paper_JBHI_R1/main/fig/{fig1_architecture,fig2_calibration_strata}.{pdf,png}
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path("CAST_ROOT")
P26 = ROOT / "reports" / "phase2_6"
OUT = ROOT / "paper_JBHI_R1" / "main" / "fig"
DS = ["hpo", "do", "go"]
DSN = {"hpo": "HPO", "do": "DO", "go": "GO"}
COL = {"hpo": "#1b4965", "do": "#c1440e", "go": "#3c7a89"}
# Physical width of Fig. 2 in the page. 7.16 in = \textwidth (two columns);
# 5.73 in = 0.80\textwidth, which is what the page budget allows.
WIDTH_IN = 5.73
plt.rcParams.update({"font.size": 7.5, "figure.dpi": 300, "savefig.bbox": "tight",
                     "axes.linewidth": 0.7, "xtick.major.width": 0.7,
                     "ytick.major.width": 0.7, "font.family": "serif"})


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}")
    plt.close(fig)
    print(f"[fig  ] {stem}")


# --------------------------------------------------------------------------- #
def fig1():
    """Boxes-and-arrows, plain text only (matplotlib mathtext has no \\textbf)."""
    fig, ax = plt.subplots(figsize=(7.16, 2.05))
    ax.set_xlim(0, 100); ax.set_ylim(0, 32); ax.axis("off")

    def box(x, y, w, h, text, fc="#f2f2f2", ec="0.35", fs=6.9, lw=0.8, weight="normal"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.0",
                                    fc=fc, ec=ec, lw=lw, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                zorder=3, linespacing=1.4, fontweight=weight)

    def arrow(x1, y1, x2, y2, c="0.35", lw=0.8, rad=0.0):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=6,
                                     lw=lw, color=c, zorder=1, shrinkA=1.0, shrinkB=1.0,
                                     connectionstyle=f"arc3,rad={rad}"))

    ax.text(10, 30.2, "Offline", fontsize=7.0, style="italic", ha="center", color="0.4")
    ax.text(37, 30.2, "Three indexes, one shared candidate pool",
            fontsize=7.0, style="italic", ha="center", color="0.4")
    ax.text(80, 30.2, "Query time", fontsize=7.0, style="italic", ha="center", color="0.4")

    box(1.0, 20.5, 18, 6.4, "Ontology $\\mathcal{O}$\n(concepts, is-a DAG)")
    box(1.0, 11.0, 18, 6.4, "Concept text $\\tau(v)$\nlabel + definition\n+ one synonym", fs=6.5)
    arrow(10, 20.5, 10, 17.4)

    box(24, 22.0, 22, 5.4, "Dense text index (HNSW)", fc="#e8eef2")
    box(24, 14.6, 22, 5.4, "BM25 (inverted index)", fc="#e8eef2")
    box(24, 6.0, 22, 6.6, "Structural embedding\n(margin ranking,\ngeometry-agnostic)",
        fc="#f6e4dc", fs=6.5)
    arrow(19, 15.5, 24, 24.7, rad=-0.12)
    arrow(19, 14.2, 24, 17.3, rad=-0.10)
    arrow(19, 23.0, 24, 9.3, rad=0.10)

    box(49.5, 14.0, 12, 9.0, "candidate\npool\n$C_E\\cup C_B\\cup C_S$", fc="#fafafa", fs=6.6)
    for y in (24.7, 17.3, 9.3):
        arrow(46, y, 49.5, 18.5, rad=0.0)

    box(65.0, 14.5, 23.5, 9.5,
        "Calibrated combination\n"
        "$s=(1\\!-\\!\\alpha\\!-\\!\\beta)\\,z(s_E)$\n"
        "$+\\;\\beta\\,z(s_B)\\;+\\;\\alpha\\,z(s_S)$",
        fc="#fdece4", ec="#c1440e", lw=1.1, fs=6.6)
    arrow(61.5, 18.5, 65.0, 19.3)
    box(91.5, 16.3, 8.0, 6.0, "top-$k$", fc="#fafafa")
    arrow(88.5, 19.3, 91.5, 19.3)

    box(59.0, 3.5, 40.0, 8.5,
        "Weights are constants chosen once on validation\n"
        "($\\alpha^{\\star}=0.4$, $\\beta\\approx0.15$–$0.2$), not a classifier's posterior.\n"
        "Q-E queries are routed to the text index by type.",
        fc="#ffffff", ec="#c1440e", lw=1.0, fs=6.6)
    arrow(76, 12.0, 76, 14.5, c="#c1440e", lw=1.0)

    ax.add_patch(FancyBboxPatch((3.0, 3.0), 14, 4.6,
                                boxstyle="round,pad=0.4,rounding_size=1.0",
                                fc="#ffffff", ec="0.2", lw=0.9, zorder=2))
    ax.text(10.0, 5.3, "query $q$", fontsize=7.0, ha="center", va="center",
            color="0.2", zorder=3)
    for y in (24.7, 17.3, 9.3):
        arrow(17.0, 5.5, 24.0, y, c="0.2", lw=0.8, rad=-0.18)
    # T103.1: owned by Fig/code/fig1_architecture.py. This was the second
    # writer of the same file.
    raise RuntimeError("fig1_architecture is owned by Fig/code/fig1_architecture.py")


# --------------------------------------------------------------------------- #
def fig2():
    als = pd.read_csv(P26 / "alpha_sensitivity.csv")
    fct = pd.read_csv(P26 / "fusion_control.csv")

    # Drawn at the size it is placed (0.80\textwidth = 5.73 in), so the type is
    # never optically shrunk by \includegraphics -- see PHASE3_5_report.md.
    fig = plt.figure(figsize=(WIDTH_IN, 2.30))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.65], wspace=0.24)
    axL, axR = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    # ---------------- left: weight sensitivity, both working points --------- #
    for ds in DS:
        g = als[(als.dataset == ds) & (als.protocol == "inductive")].sort_values("alpha")
        axL.plot(g.alpha, g.test_hits10, c=COL[ds], marker="o", ms=2.4, lw=1.2,
                 label=DSN[ds], zorder=3)
        axL.fill_between(g.alpha, g.lo, g.hi, color=COL[ds], alpha=0.15, lw=0)
    b = als[(als.dataset == "go") & (als.protocol == "inductive")].iloc[0]
    axL.axvspan(b.band80_lo, b.band80_hi, color="0.85", zorder=0)
    axL.axvline(0.4, color="#c1440e", lw=1.0, zorder=2)
    axL.axvline(0.89, color="0.25", lw=1.0, ls="--", zorder=2)

    for ds in DS:
        g = als[(als.dataset == ds) & (als.protocol == "inductive")].set_index("alpha")
        axL.plot([0.4], [g.loc[0.4, "test_hits10"]], marker="o", ms=5, mfc="none",
                 mec="#c1440e", mew=1.3, zorder=5)
        y89 = np.interp(0.89, g.index.values, g.test_hits10.values)
        axL.plot([0.89], [y89], marker="X", ms=5.5, color="0.15", zorder=5)

    axL.annotate("R0 gate\nworking point\n$\\alpha\\approx0.89$", xy=(0.89, 0.36),
                 xytext=(0.60, 0.185), fontsize=6.3, ha="center", color="0.15",
                 arrowprops=dict(arrowstyle="->", lw=0.7, color="0.35"))
    axL.annotate("CaST\n$\\alpha^\\star=0.4$", xy=(0.40, 0.655), xytext=(0.09, 0.685),
                 fontsize=6.3, ha="left", color="#c1440e",
                 arrowprops=dict(arrowstyle="->", lw=0.7, color="#c1440e"))
    axL.set_xlabel("mixing weight $\\alpha$ on the structural branch")
    axL.set_ylabel("Q-H parent Hits@10")
    axL.set_ylim(0.15, 0.75); axL.set_xlim(-0.03, 1.03)
    axL.legend(fontsize=6.3, frameon=False, loc="lower left", handlelength=1.2,
               borderpad=0.1, labelspacing=0.25)
    axL.set_title("(a) the weight is the whole story", fontsize=7.6, pad=3)

    # ---------------- right: the two second signals by stratum -------------- #
    sysord = [("euclid_text", "Dense text", "0.68"),
              ("bm25", "BM25", "0.40"),
              ("bm25_dense_const", "BM25+dense", "#3c7a89"),
              ("alpha_const", "CaST-2", "#c1440e"),
              ("triple_const", "CaST-3", "#7b2d26")]
    layers = ["L-sub", "L-part", "L-zero"]
    xs, ticks, labels, seps = [], [], [], []
    pos = 0.0
    for ds in DS:
        for L in layers:
            xs.append((ds, L, pos)); ticks.append(pos); labels.append(L)
            pos += 1.0
        seps.append(pos - 0.5)
        pos += 0.60
    wid = 0.163
    for j, (s, lab, c) in enumerate(sysord):
        X, Y = [], []
        for ds, L, p in xs:
            q = fct[(fct.section == "level") & (fct.query_set == "inductive_eval")
                    & (fct.protocol == "inductive") & (fct.dataset == ds)
                    & (fct.layer == L) & (fct.system == s)]
            X.append(p + (j - 2) * wid)
            Y.append(float(q["value"].iloc[0]) if len(q) else np.nan)
        axR.bar(X, Y, width=wid, color=c, label=lab, zorder=3)
    for x in seps[:-1]:
        axR.axvline(x + 0.22, color="0.8", lw=0.7, zorder=0)
    axR.set_xticks(ticks)
    axR.set_xticklabels(labels, fontsize=6.2, rotation=30, ha="right",
                        rotation_mode="anchor")
    axR.tick_params(axis="x", pad=1)
    for i, ds in enumerate(DS):
        axR.text(np.mean([p for d, _, p in xs if d == ds]), 0.935, DSN[ds],
                 ha="center", fontsize=7.4, transform=axR.get_xaxis_transform())
    axR.set_ylim(0, 0.93)
    axR.set_ylabel("Q-H parent Hits@10")
    axR.legend(fontsize=6.0, frameon=False, ncol=5, loc="upper center",
               bbox_to_anchor=(0.5, -0.15), handlelength=0.9, columnspacing=0.9)
    axR.set_title("(b) BM25 owns L-sub; only structure operates on L-zero",
                  fontsize=7.6, pad=3)
    save(fig, "fig2_calibration_strata")


if __name__ == "__main__":
    fig1()
    fig2()
