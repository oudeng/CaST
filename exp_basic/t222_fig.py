#!/usr/bin/env python
"""T2.22 figure [SM]: gate-flip degradation at d=256, both geometries overlaid.

Rows alternate absolute Hits@10 and retention (normalized to p=0) for HPO-5k
and DO-5k; columns are the three query families. Four curves per panel:
{hard routing, soft mixing} x {lorentz, euclidean twin}. Error bars are the
across-flip-seed std, bands are the query-level bootstrap 95% CI.

Reads only reports/phase2/gate_flip_d256*.csv; writes PDF+PNG next to them.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DATASETS = [("hpo", "HPO-5k"), ("do", "DO-5k")]
FAMILIES = [("QE", "Q-E"), ("QH", "Q-H"), ("QM", "Q-M")]
STYLE = {  # (system, geometry) -> colour, marker, linestyle, label
    ("hard", "lorentz"): ("#d62728", "s", "-", "hard routing · lorentz"),
    ("hard", "euclidean"): ("#d62728", "s", "--", "hard routing · euclid twin"),
    ("soft", "lorentz"): ("#1f77b4", "o", "-", "soft mixing · lorentz"),
    ("soft", "euclidean"): ("#1f77b4", "o", "--", "soft mixing · euclid twin"),
}

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report_dir", default="../reports/phase2")
    ap.add_argument("--metric", default="hits10")
    ap.add_argument("--stem", default="fig_gate_flip_d256")
    args = ap.parse_args()

    rep = Path(args.report_dir)
    A = pd.read_csv(rep / "gate_flip_d256.csv")
    A = A[(A.flip_seed == -1) & (A.metric == args.metric)]
    R = pd.read_csv(rep / "gate_flip_d256_retention.csv")
    R = R[R.metric == args.metric]

    nr, nc = 2 * len(DATASETS), len(FAMILIES)
    fig, axes = plt.subplots(nr, nc, figsize=(2.55 * nc, 1.95 * nr), squeeze=False)

    for di, (ds, dlab) in enumerate(DATASETS):
        for j, (fam, flab) in enumerate(FAMILIES):
            ax_abs, ax_ret = axes[2 * di][j], axes[2 * di + 1][j]
            for (syst, geom), (col, mk, ls, lab) in STYLE.items():
                a = A[(A.dataset == ds) & (A.family == fam) &
                      (A.system == syst) & (A.geometry == geom)].sort_values("p")
                ax_abs.errorbar(a.p, a["mean"], yerr=a.seed_std, fmt=mk, ls=ls,
                                color=col, ms=3.0, lw=1.2, capsize=2, label=lab)
                ax_abs.fill_between(a.p, a.lo, a.hi, color=col, alpha=0.10, lw=0)

                r = R[(R.dataset == ds) & (R.family == fam) &
                      (R.system == syst) & (R.geometry == geom)].sort_values("p")
                ax_ret.errorbar(r.p, r.retention, yerr=r.ret_seed_std, fmt=mk, ls=ls,
                                color=col, ms=3.0, lw=1.2, capsize=2)
                ax_ret.fill_between(r.p, r.ret_lo, r.ret_hi, color=col, alpha=0.10, lw=0)

            ax_ret.axhline(1.0, color="0.35", lw=0.8, ls=":")
            ax_ret.plot(a.p, 1.0 - a.p, color="0.45", lw=0.8, ls="-.",
                        label=r"$1-p$" if (di == 0 and j == 0) else None)
            n = int(a.n.iloc[0])
            ax_abs.set_title(f"{flab}  (n={n})")
            if j == 0:
                ax_abs.set_ylabel(f"{dlab}\nHits@10")
                ax_ret.set_ylabel(f"{dlab}\nretention")
            ax_ret.set_xlabel("gate flip probability $p$")
            for ax in (ax_abs, ax_ret):
                ax.grid(alpha=0.25, lw=0.5)
                ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
            if di == 0 and j == 0:
                ax_ret.legend(loc="lower left", framealpha=0.9)
            if di == 0 and j == nc - 1:
                ax_abs.legend(loc="best", framealpha=0.9, ncol=1)

    fig.suptitle("[SM] Controlled gate flip at d=256 — e_q kept clean, only the gate "
                 "decision corrupted with probability $p$", y=1.002, fontsize=8.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(rep / f"{args.stem}.{ext}")
    plt.close(fig)
    print(f"  wrote {rep/args.stem}.pdf/.png")


if __name__ == "__main__":
    main()
