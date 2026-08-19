#!/usr/bin/env python
"""T2.13/T2.14 figure: the decisive contrast -- geometry x protocol at d=256.

Two rows, two columns (HPO-5k / DO-5k):

  row 1  Q-H Parent Hits@10 of the FULL ROUTED SYSTEM (hyem_soft) at d=256
         under each of the three supervision protocols, one bar per geometry,
         with euclid_text (no graph supervision at all) as the dashed reference.
         Error bars are per-query percentile bootstrap 95% CIs (seed 0).
         The gap between a bar and the dashed line is the twin of the +0.163 /
         +0.170 reading in GO_NOGO.md 2b; the gap BETWEEN the two bars is the
         geometry effect that reading was missing.

  row 2  lorentz - euclidean-twin, the pre-registered decision quantity, with
         its paired-bootstrap 95% CI (seed 0, filled marker) and the 5-seed
         mean +/- std of the same contrast (open marker with caps) from T2.14.
         Zero line dashed; the `inductive` column is the pre-registered cell and
         is shaded.

Marked [SM] or [主文] in the caption line printed to stdout, per Phase 2B.

Inputs (all written by the T2.13 / T2.14 aggregators):
  reports/phase2/geometry_control_protocols.csv
  reports/phase2/geometry_control_protocols_tests.csv
  reports/phase2/multiseed_robustness.csv   (optional; row 2 open markers)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATASETS = [("hpo", "HPO-5k"), ("do", "DO-5k")]
PROTOCOLS = [("full", "full\n(transductive)"), ("holdout", "edge holdout"),
             ("inductive", "fully inductive")]
GEOM = [("lorentz", "hyperbolic (Lorentz)", "#1f77b4"),
        ("euclidean", "Euclidean twin", "#d62728")]
METRIC = "QH_parent_hits10"
DIM = 256
METHOD = "hyem_soft"
QSET = "inductive_eval"

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report_dir", default="../reports/phase2")
    ap.add_argument("--layer", default="all")
    ap.add_argument("--stem", default="fig_geometry_protocol_d256")
    ap.add_argument("--placement", default="主文", help="主文 or SM")
    args = ap.parse_args()

    rd = Path(args.report_dir)
    lev = pd.read_csv(rd / "geometry_control_protocols.csv")
    tst = pd.read_csv(rd / "geometry_control_protocols_tests.csv")
    ms_path = rd / "multiseed_robustness.csv"
    ms = pd.read_csv(ms_path) if ms_path.exists() else None

    lev = lev[(lev.dim == DIM) & (lev.metric == METRIC) & (lev.layer == args.layer)
              & (lev.query_set == QSET)]
    geo = tst[(tst.family.isin(["P_primary", "S_geometry_main"])) & (tst.dim == DIM)
              & (tst.metric == METRIC) & (tst.layer == args.layer)
              & (tst.method == METHOD)]

    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.5),
                             gridspec_kw={"height_ratios": [2.0, 1.25]})
    x = np.arange(len(PROTOCOLS))
    w = 0.34

    for col, (ds, title) in enumerate(DATASETS):
        ax = axes[0][col]
        for gi, (g, glab, gc) in enumerate(GEOM):
            m, lo, hi = [], [], []
            for p, _ in PROTOCOLS:
                r = lev[(lev.geometry == g) & (lev.dataset == ds) & (lev.protocol == p)
                        & (lev.method == METHOD)]
                if len(r):
                    r = r.iloc[0]
                    m.append(r["mean"]); lo.append(r["mean"] - r["lo"]); hi.append(r["hi"] - r["mean"])
                else:
                    m.append(np.nan); lo.append(0); hi.append(0)
            ax.bar(x + (gi - 0.5) * w, m, w, color=gc, alpha=0.85, label=glab,
                   yerr=[lo, hi], capsize=2.2, error_kw={"lw": 0.8})
        # euclid_text reference, per protocol (it moves with index shrinkage)
        tm = [lev[(lev.geometry == "lorentz") & (lev.dataset == ds) & (lev.protocol == p)
                  & (lev.method == "euclid_text")]["mean"].mean() for p, _ in PROTOCOLS]
        for i, v in enumerate(tm):
            ax.plot([i - 0.55, i + 0.55], [v, v], "--", color="0.25", lw=1.1,
                    label="euclid_text (no graph supervision)" if i == 0 else None)
        ax.set_xticks(x); ax.set_xticklabels([l for _, l in PROTOCOLS])
        ax.set_title(f"{title}   $d$=256, hyem_soft")
        ax.set_ylim(0, max(1e-6, np.nanmax(lev["mean"]) * 1.25))
        ax.axvspan(1.5, 2.5, color="0.92", zorder=0)
        if col == 0:
            ax.set_ylabel("Q-H Parent Hits@10")
            ax.legend(frameon=False, loc="upper left", ncol=1)
        ax.grid(axis="y", lw=0.4, alpha=0.4)

        # ---- row 2: the decision quantity -----------------------------------
        ax2 = axes[1][col]
        d0, e0 = [], []
        for p, _ in PROTOCOLS:
            r = geo[(geo.dataset == ds) & (geo.protocol == p)]
            if len(r):
                r = r.iloc[0]
                d0.append(r["diff_mean"])
                e0.append([r["diff_mean"] - r["diff_lo"], r["diff_hi"] - r["diff_mean"]])
            else:
                d0.append(np.nan); e0.append([0, 0])
        e0 = np.array(e0).T
        ax2.errorbar(x - 0.09, d0, yerr=e0, fmt="o", ms=4, color="#333333", lw=1.1,
                     capsize=2.5, label="seed 0, per-query bootstrap CI")

        if ms is not None:
            sub = ms[(ms.scope == "agg_all") & (ms.quantity == "geom_diff")
                     & (ms.dataset == ds) & (ms.dim == DIM) & (ms.method == METHOD)
                     & (ms.layer == args.layer) & (ms.metric == METRIC)]
            mm, ee = [], []
            for p, _ in PROTOCOLS:
                r = sub[sub.protocol == p]
                if len(r):
                    r = r.iloc[0]
                    mm.append(r["mean"]); ee.append(0.0 if pd.isna(r["std"]) else r["std"])
                else:
                    mm.append(np.nan); ee.append(0.0)
            ax2.errorbar(x + 0.09, mm, yerr=ee, fmt="s", ms=4, mfc="none",
                         color="#1f77b4", lw=1.1, capsize=2.5,
                         label="9 seed configs, mean $\\pm$ std")

        ax2.axhline(0, color="0.3", ls="--", lw=0.9)
        ax2.axvspan(1.5, 2.5, color="0.92", zorder=0)
        ax2.set_xticks(x); ax2.set_xticklabels([l for _, l in PROTOCOLS])
        ax2.grid(axis="y", lw=0.4, alpha=0.4)
        if col == 0:
            ax2.set_ylabel("lorentz $-$ Euclidean twin")
            ax2.legend(frameon=False, loc="best")
        ax2.set_title("pre-registered decision cell shaded", fontsize=7, color="0.35")

    lo = min(ax.get_ylim()[0] for ax in axes[1])
    hi = max(ax.get_ylim()[1] for ax in axes[1])
    for ax in axes[1]:
        ax.set_ylim(lo, hi)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        p = rd / f"{args.stem}.{ext}"
        fig.savefig(p)
        print(f"wrote {p}")
    print(f"[{args.placement}] geometry x protocol at d=256; top: level of the routed "
          f"system vs the text baseline, bottom: the pre-registered contrast.")


if __name__ == "__main__":
    main()
