#!/usr/bin/env python
"""Figure for T2.2d: what the extra embedding dimensions actually buy.

Row 1  edge-reconstruction MAP vs d, training edges vs held-out edges, plus the
       uniform-random reference. The `full` protocol is the control: there the
       "held-out" edges were in fact trained on, so its two curves must coincide.
Row 2  hierarchy-quality of the same embeddings vs d: scale-corrected average
       distortion (left axis) and Spearman rho against graph shortest path
       (right axis), both measured on the `full` (R0-protocol) model.

Reads only data_R1/memtest/*.csv; writes PDF+PNG into reports/phase2/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "figure.dpi": 150, "savefig.bbox": "tight"})

DIMS = [32, 64, 128, 256]
DS = [("hpo", "HPO-5k"), ("do", "DO-5k")]
C_TRAIN = "#1f77b4"
C_HELD = "#d62728"
C_HELD_SUP = "#ff9896"
C_DIST = "#2ca02c"
C_RHO = "#9467bd"


def series(df, ds, proto, edge_set, col="mean"):
    d = df[(df.dataset == ds) & (df.protocol == proto) & (df.edge_set == edge_set)]
    d = d.set_index("dim").reindex(DIMS)
    return d[col].values, d["lo"].values, d["hi"].values


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--memtest_root", default="data_R1/memtest")
    ap.add_argument("--out_dir", default="../reports/phase2")
    args = ap.parse_args()

    root = Path(args.memtest_root)
    out_dir = Path(args.out_dir)
    m = pd.read_csv(root / "edge_reconstruction_map.csv")
    m = m[m.metric == "MAP"]
    dist = pd.read_csv(root / "distortion.csv")
    rnd = float(m["random_MAP_ref"].iloc[0])

    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.6))

    # ---- row 1: edge reconstruction MAP -------------------------------------
    for j, (ds, name) in enumerate(DS):
        ax = axes[0, j]
        for proto, ls, lbl in (("full", "-", "full (R0 protocol)"),
                               ("holdout", "--", "holdout (T2.2b)")):
            y, lo, hi = series(m, ds, proto, "train_edge")
            ax.plot(DIMS, y, ls, color=C_TRAIN, marker="o", ms=3.5, lw=1.4,
                    label=f"train edges, {lbl}")
            ax.fill_between(DIMS, lo, hi, color=C_TRAIN, alpha=0.12, lw=0)
        y, lo, hi = series(m, ds, "full", "heldout_edge")
        ax.plot(DIMS, y, "-", color=C_HELD, marker="s", ms=3.5, lw=1.4,
                label="held-out edges, full  (= trained on!)")
        ax.fill_between(DIMS, lo, hi, color=C_HELD, alpha=0.12, lw=0)
        for proto, c, mk, lbl in (("holdout", C_HELD, "s", "held-out edges, holdout (T2.2b)"),
                                  ("inductive", C_HELD_SUP, "^", "held-out edges, inductive (T2.2c)")):
            y, lo, hi = series(m, ds, proto, "heldout_edge")
            ax.plot(DIMS, y, "--", color=c, marker=mk, ms=3.5, lw=1.4, label=lbl)
        ax.axhline(rnd, color="0.4", lw=0.8, ls=":", label=f"uniform-random MAP ({rnd:.4f})")
        ax.set_xscale("log", base=2)
        ax.set_xticks(DIMS)
        ax.set_xticklabels([str(d) for d in DIMS])
        ax.set_yscale("log")
        ax.set_ylim(5e-4, 1.3)
        ax.set_xlabel("embedding dimension $d$")
        if j == 0:
            ax.set_ylabel("edge-reconstruction MAP\n(log scale)")
        ax.set_title(f"({chr(97+j)}) {name} — parent reconstruction from $x_c$")
        ax.grid(alpha=0.25, lw=0.5)
        if j == 0:
            ax.legend(loc="center left", framealpha=0.9)

    # ---- row 2: hierarchy quality of the SAME embeddings ---------------------
    for j, (ds, name) in enumerate(DS):
        ax = axes[1, j]
        d = dist[(dist.dataset == ds) & (dist.protocol == "full")].set_index("dim").reindex(DIMS)
        ax.plot(DIMS, d["avg_distortion_scaled"].values, "-", color=C_DIST,
                marker="o", ms=3.5, lw=1.4, label="avg distortion (scale-corrected)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(DIMS)
        ax.set_xticklabels([str(x) for x in DIMS])
        ax.set_xlabel("embedding dimension $d$")
        ax.set_ylim(0, 0.32)
        if j == 0:
            ax.set_ylabel("avg distortion  (lower = better)", color=C_DIST)
        ax.tick_params(axis="y", labelcolor=C_DIST)
        ax.grid(alpha=0.25, lw=0.5)

        ax2 = ax.twinx()
        ax2.plot(DIMS, d["spearman"].values, "--", color=C_RHO, marker="^", ms=3.5,
                 lw=1.4, label=r"Spearman $\rho$ vs $d_G$")
        ax2.set_ylim(0, 0.7)
        if j == 1:
            ax2.set_ylabel(r"Spearman $\rho$ vs graph distance", color=C_RHO)
        ax2.tick_params(axis="y", labelcolor=C_RHO)
        ax.set_title(f"({chr(99+j)}) {name} — hierarchy quality ($u_{{hyem}}$, full)")
        if j == 0:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc="upper center", framealpha=0.9)

    # matplotlib's default font has no CJK glyphs; the [主文] / [SM] tag lives in
    # the report text and the caption, the figure itself carries the ASCII form.
    fig.suptitle("[MAIN TEXT] T2.2d - extra dimensions buy memorised edges, not a better hierarchy",
                 fontsize=9, y=1.005)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"T22d_memorization.{ext}")
    plt.close(fig)
    print(f"wrote {out_dir/'T22d_memorization'}.pdf/.png")

    # ---------------- companion figure: the retrieval side (T2.2b/c) ---------
    mt = pd.read_csv(root / "memorization_test.csv")
    mt = mt[(mt.metric == "QH_parent_hits10") & (mt.query_set == "inductive_eval")
            & (mt.layer == "all")]
    protos = [("full", "#1f77b4", "-", "full (transductive, R0)"),
              ("holdout", "#ff7f0e", "--", "holdout (T2.2b)"),
              ("inductive", "#d62728", "-.", "inductive (T2.2c)")]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5))
    for j, (ds, name) in enumerate(DS):
        ax = axes[j]
        for meth, mk in (("hyem_no_gate", "o"), ("hyem_soft", "^")):
            for proto, c, ls, plbl in protos:
                d = mt[(mt.dataset == ds) & (mt.protocol == proto) & (mt.method == meth)]
                d = d.set_index("dim").reindex(DIMS)
                ax.plot(DIMS, d["mean"].values, ls, color=c, marker=mk, ms=3.2,
                        lw=1.3, alpha=1.0 if meth == "hyem_soft" else 0.55,
                        label=f"{meth} / {plbl}")
        txt = mt[(mt.dataset == ds) & (mt.method == "euclid_text")
                 & (mt.protocol == "inductive")]["mean"].iloc[0]
        ax.axhline(txt, color="0.35", lw=0.9, ls=":", label="euclid_text (no graph supervision)")
        ax.set_xscale("log", base=2); ax.set_xticks(DIMS)
        ax.set_xticklabels([str(x) for x in DIMS])
        ax.set_xlabel("embedding dimension $d$")
        if j == 0:
            ax.set_ylabel("Q-H parent Hits@10")
        ax.set_ylim(0, 0.85)
        ax.set_title(f"({chr(97+j)}) {name}")
        ax.grid(alpha=0.25, lw=0.5)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), framealpha=0.9)
    fig.suptitle("[SM] T2.2b/c - retrieval Q-H under the three supervision protocols "
                 "(n=453 HPO / 454 DO answerable queries)", fontsize=8.5, y=1.03)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"T22bc_protocols.{ext}")
    plt.close(fig)
    print(f"wrote {out_dir/'T22bc_protocols'}.pdf/.png")


if __name__ == "__main__":
    main()
