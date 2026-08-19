#!/usr/bin/env python
"""Phase 9 -- the two main-text figures.

Fig. 1  CaST's architecture, redrawn for four signals. The R1 draft's diagram
        predates the traversal channel and the per-protocol constants, so it is
        rebuilt here rather than edited, and it is a script so it stays in step
        with the Method section.
Fig. 2  Two panels. Left: the structure weight sweep with R0's operating point
        and CaST-2's published constant both marked -- one picture of why the
        original system failed. Right: which signal works in which lexical
        stratum, which is the complementarity the fusion exploits.

Inputs are the CSVs written by t91_main_floats.py. No number is typed here.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# T74.1: these were absolute paths to one machine -- the same defect Phase 49
# found in t241 and Phase 62 in t601. Derived from this file's own location now.
ROOT = Path(__file__).resolve().parent.parent.parent
SRC = ROOT / "rewrite_package" / "data" / "main_tables"
FIG = ROOT / "paper_JBHI_R1" / "main" / "fig"
# T76.6 -- matplotlib stamps /CreationDate into every PDF, so two runs of an
# unchanged script differ in exactly two bytes. That made "the artefact is
# byte-identical" untestable for figures, which is the one artefact class that
# has already shipped wrong once (Figure 2, Phase 74). Passing CreationDate=None
# omits the field, so a figure that differs now differs in its content.
PDFMETA = {"CreationDate": None}

# the frozen final system's key in the result CSVs; five features, per-protocol
# constants. Named once so a future rename cannot leave the figure behind again.
FINAL_SYS = "cast5"
DSN = {"hpo": "HPO", "do": "DO", "go": "GO"}
COL = {"hpo": "#1b6ca8", "do": "#c1440e", "go": "#2e7d32"}

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 8.5, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


# --------------------------------------------------------------------------- #
def fig1():
    """Left-to-right dataflow. Deliberately plain: the figure has to survive
    being printed in one column at 300 dpi, so no rotated text, no overlapping
    labels, and no LaTeX bold (matplotlib's mathtext would render it verbatim)."""
    fig, ax = plt.subplots(figsize=(7.1, 2.9))
    ax.set_xlim(0, 128); ax.set_ylim(-3, 48); ax.axis("off")

    def box(x, y, w, h, text, fc="#ffffff", fs=7.2, ec="#333333"):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.5,rounding_size=1.4",
                                    linewidth=0.7, facecolor=fc, edgecolor=ec))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, linespacing=1.4)

    def arrow(x1, y1, x2, y2, lw=0.7, ls="-", col="#333333"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=7, linewidth=lw, linestyle=ls,
                                     color=col, shrinkA=0, shrinkB=0))

    box(0, 18, 13, 8, "query", fc="#f2f2f2")
    box(17, 18, 19, 8, "family gate\n(between-family\ndecision only)", fc="#fdf3e3")
    arrow(13, 22, 17, 22)

    # entity-centric branch
    box(41, 33, 26, 8, "text index only\n(bypasses fusion)", fc="#f2f2f2")
    arrow(36, 24, 41, 35)
    ax.text(37.0, 31.5, "entity-centric", fontsize=6.4, style="italic", ha="left")

    # taxonomy-navigation branch: four channels
    chans = ["dense text", "BM25", "structure embedding",
             "graph traversal"]
    for i, name in enumerate(chans):
        box(41, 1 + i * 6.6, 31, 5.4, name, fc="#eaf2f8", fs=6.6)
    ax.text(56.5, 28.6, "taxonomy-navigation", fontsize=6.4, style="italic", ha="center")
    for i in range(len(chans)):
        arrow(36, 20, 41, 3.7 + i * 6.6, lw=0.45)

    box(78, 6, 18, 15, "shared\ncandidate pool\n(union of the\nfour top-200s)", fc="#f7f7f7")
    for i in range(len(chans)):
        arrow(72, 3.7 + i * 6.6, 78, 13.5, lw=0.45)

    box(100, 6, 23, 15,
        "per-query $z$-score,\nweighted sum with\npublished constants\n"
        "(one vector per\nprotocol)", fc="#fdf3e3", fs=6.9)
    arrow(96, 13.5, 100, 13.5)
    ax.text(105, 2.6, "top-$k$ parents", fontsize=7.2, ha="center")
    arrow(105, 6, 105, 4.0)
    # the entity-centric path bypasses fusion entirely; route it above the boxes
    ax.plot([67, 124.5, 124.5, 116], [37, 37, 2.6, 2.6], lw=0.55, ls="--",
            color="#333333")
    arrow(117, 2.6, 114.5, 2.6, lw=0.55, ls="--")
    ax.text(93, 38.4, "verbatim lookup, bypasses fusion", fontsize=6.3,
            style="italic", ha="center")
    # T103.1: Figure 1 is now produced by Fig/code/fig1_architecture.py and
    # copied in by t1031_sync_figs.py, which asserts the two trees are
    # byte-identical. A file may have exactly one producer; t32_figs.py was
    # writing this same PDF as well, so whichever ran last won.
    raise RuntimeError(
        "fig1_architecture is owned by Fig/code/fig1_architecture.py; "
        "run it and then exp_basic/t1031_sync_figs.py --sync")


# --------------------------------------------------------------------------- #
def fig2():
    a = pd.read_csv(SRC / "fig2_left_alpha_sensitivity.csv")
    s = pd.read_csv(SRC / "fig2_right_strata.csv")
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.1, 2.45),
                                   gridspec_kw={"width_ratios": [1.0, 1.25]})

    for ds in ("hpo", "do", "go"):
        g = a[a.dataset == ds].sort_values("alpha")
        axL.plot(g.alpha, g.test_hits10, marker="o", ms=2.4, color=COL[ds], label=DSN[ds])
        axL.fill_between(g.alpha, g.lo, g.hi, color=COL[ds], alpha=0.12, linewidth=0)
    axL.axvline(0.4, color="#333333", lw=0.8, ls="--")
    axL.axvline(0.89, color="#a11", lw=0.8, ls=":")
    # Label the two vertical rules above the curves rather than beside them: at
    # alpha=0.89 all three curves are still descending through the band the old
    # callout occupied, and the 0.4 label landed on the legend.
    lo_y, hi_y = float(a.test_hits10.min()), float(a.hi.max())
    axL.set_ylim(lo_y - 0.055, hi_y + 0.105)
    top = hi_y + 0.085
    axL.annotate(r"published $\alpha{=}0.4$", xy=(0.4, top), fontsize=6.4,
                 ha="center", va="top")
    axL.annotate(r"gate's $\alpha{\approx}0.89$", xy=(0.89, top), fontsize=6.4,
                 ha="center", va="top", color="#a11")
    axL.set_xlabel(r"structure weight $\alpha$ (CaST w/o BM25 or traversal)")
    axL.set_ylabel("Parent Hits@10")
    axL.set_xlim(-0.02, 1.02)
    axL.legend(frameon=False, loc="lower left", handlelength=1.2, fontsize=6.6)
    axL.set_title("(a) the weight is load-bearing", loc="left")

    # T74.1: the last bar was keyed on "cast4" -- the superseded global,
    # four-feature, max-only configuration. The data file has carried a "cast5"
    # row all along (and was refreshed on 2026-08-08), so this is not a stale
    # input: the script asked for the wrong system. The figure was also last
    # drawn on 2026-08-01, before the final system was frozen, so BOTH defects
    # had to be present for the sixth review to compute 0.7378/0.5338 off the
    # bars and recognise them as the retired configuration.
    SYS = [("bm25", "BM25"), ("dense", "dense"), ("structure", "structure"),
           ("traverse", "traversal"), (FINAL_SYS, "CaST")]
    STR = [("lzero_label", "L-zero"), ("ALL", "all queries")]
    g = s[(s.stratum.isin([k for k, _ in STR]))]
    width, xs = 0.36, np.arange(len(SYS))
    for j, (st, stn) in enumerate(STR):
        vals = [g[(g.stratum == st) & (g.system == sy)].value.mean() for sy, _ in SYS]
        axR.bar(xs + (j - 0.5) * width, vals, width * 0.92,
                color=["#9ec6e0", "#f2b48a"][j], edgecolor="#333", linewidth=0.4, label=stn)
    axR.set_xticks(xs); axR.set_xticklabels([n for _, n in SYS], rotation=12)
    axR.set_ylabel("Parent Hits@10")
    axR.legend(frameon=False, loc="upper left", handlelength=1.0)
    axR.set_title("(b) which signal works where", loc="left")
    axR.set_ylim(0, 0.92)
    for sp in ("top", "right"):
        axL.spines[sp].set_visible(False); axR.spines[sp].set_visible(False)
    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIG / "fig2_calibration_strata.pdf", metadata=PDFMETA)
    fig.savefig(FIG / "fig2_calibration_strata.png", dpi=300)
    plt.close(fig)
    print("[write] fig2_calibration_strata.{pdf,png}")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    # T110: fig1() raises -- Fig/code/fig1_architecture.py owns it since
    # Phase 103. Calling it here meant `python t92_main_figs.py` died before
    # reaching fig2, so fig2 had no runnable producer either. Same shape as
    # t31: a retirement guard that also blocks the half still alive.
    fig2()
