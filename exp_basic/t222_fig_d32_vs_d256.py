#!/usr/bin/env python
"""T2.22 companion figure [SM]: the d=32 "flipping the gate helps" artefact.

One panel per dataset, Q-H retention vs p, d=32 (Phase 1, data_R1/alpha/
gate_flip.csv) against d=256 (this task, lorentz arm). At d=32 hard routing's
retention runs to 5.7x because the gate sent Q-H to a hyperbolic branch whose
Hits@10 was 0.048; at d=256 the branch is worth 0.539 and the retention curve
falls below 1 everywhere. Log y-axis, since the two regimes differ by ~6x.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1_csv", default="data_R1/alpha/gate_flip.csv")
    ap.add_argument("--report_dir", default="../reports/phase2")
    args = ap.parse_args()

    rep = Path(args.report_dir)
    d32 = pd.read_csv(args.phase1_csv)
    d32 = d32[(d32.subset == "5000_seed0") & (d32.metric == "hits10") & (d32.family == "QH")]
    d256 = pd.read_csv(rep / "gate_flip_d256_retention.csv")
    d256 = d256[(d256.metric == "hits10") & (d256.family == "QH") &
                (d256.geometry == "lorentz")]

    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5), squeeze=False)
    for j, (ds, dlab) in enumerate([("hpo", "HPO-5k"), ("do", "DO-5k")]):
        ax = axes[0][j]
        for syst, col in (("hard", "#d62728"), ("soft", "#1f77b4")):
            a = d32[(d32.dataset == ds) & (d32.system == syst)].sort_values("p")
            ax.plot(a.p, a.retention, "s--", color=col, ms=3, lw=1.2, alpha=0.6,
                    label=f"{syst}, d=32 (Phase 1)")
            b = d256[(d256.dataset == ds) & (d256.system == syst)].sort_values("p")
            ax.plot(b.p, b.retention, "o-", color=col, ms=3.2, lw=1.5,
                    label=f"{syst}, d=256")
            ax.fill_between(b.p, b.ret_lo, b.ret_hi, color=col, alpha=0.13, lw=0)
        ax.axhline(1.0, color="0.35", lw=0.8, ls=":")
        ax.set_yscale("log")
        ax.set_title(f"{dlab} · Q-H Hits@10 retention")
        ax.set_xlabel("gate flip probability $p$")
        if j == 0:
            ax.set_ylabel("retention (log scale)")
            ax.legend(loc="upper left", framealpha=0.9)
        ax.grid(alpha=0.25, lw=0.5)
    fig.suptitle("[SM] The d=32 artefact — flipping the gate improved Q-H — "
                 "does not survive at d=256", y=1.03, fontsize=8.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(rep / f"fig_gate_flip_d32_vs_d256_QH.{ext}")
    plt.close(fig)
    print(f"  wrote {rep/'fig_gate_flip_d32_vs_d256_QH'}.pdf/.png")


if __name__ == "__main__":
    main()
