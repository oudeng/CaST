#!/usr/bin/env python
"""Figures for T1.5: alpha curves, the L-zero layer alone, gate-flip degradation.

Reads only data_R1/alpha/*.csv; writes PDF+PNG into reports/phase1/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CONFIGS = [("hpo", "5000_seed0"), ("hpo", "20000_seed0"),
           ("do", "5000_seed0"), ("do", "20000_seed0")]
MAIN_CONFIGS = [("hpo", "20000_seed0"), ("do", "20000_seed0")]
FAMILIES = [("QE", "Q-E"), ("QH", "Q-H"), ("QM", "Q-M")]
SCHEMES = ["zscore", "temp", "minmax", "rrf"]
COLORS = {"zscore": "#1f77b4", "temp": "#d62728", "minmax": "#2ca02c", "rrf": "#9467bd"}
STYLES = {"zscore": "-", "temp": "--", "minmax": "-.", "rrf": ":"}

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def cfg_label(ds, sub):
    return f"{ds.upper()}-{sub.split('_')[0]}"


def save(fig, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{stem}.{ext}")
    plt.close(fig)
    print(f"  wrote {out_dir/stem}.pdf/.png")


def numeric_alpha(df):
    d = df[df.alpha != "gate"].copy()
    d["alpha"] = d["alpha"].astype(float)
    return d.sort_values("alpha")


def panel(ax, sw, gate, ds, sub, group, metric, show_legend=False):
    for sc in SCHEMES:
        d = numeric_alpha(sw[(sw.dataset == ds) & (sw.subset == sub) &
                             (sw.scheme == sc) & (sw.group == group) &
                             (sw.metric == metric)])
        if d.empty:
            continue
        ax.plot(d.alpha, d["mean"], STYLES[sc], color=COLORS[sc], lw=1.3, label=sc)
        ax.fill_between(d.alpha, d.lo, d.hi, color=COLORS[sc], alpha=0.13, lw=0)
        if sc == "zscore":
            j = int(np.argmax(d["mean"].values))
            ax.plot([d.alpha.values[j]], [d["mean"].values[j]], "o",
                    color=COLORS[sc], ms=4, zorder=5)
    g = gate[(gate.dataset == ds) & (gate.subset == sub) & (gate.group == group)]
    if not g.empty:
        r = g.iloc[0]
        ax.axvspan(r.gate_p05, r.gate_p95, color="0.6", alpha=0.22, lw=0, zorder=0)
        ax.axvline(r.gate_mean, color="k", lw=1.1, ls=(0, (4, 2)), zorder=1)
    ax.set_xlim(0, 1)
    ax.grid(alpha=0.25, lw=0.5)
    if show_legend:
        h, l = ax.get_legend_handles_labels()
        h.append(plt.Line2D([], [], color="k", lw=1.1, ls=(0, (4, 2))))
        l.append(r"R0 gate $\alpha$ (mean)")
        ax.legend(h, l, loc="best", framealpha=0.9)


def fig_curves(sw, gate, configs, out_dir, stem, metric="hits10"):
    nr, nc = len(configs), len(FAMILIES)
    fig, axes = plt.subplots(nr, nc, figsize=(2.5 * nc, 2.0 * nr), squeeze=False)
    for i, (ds, sub) in enumerate(configs):
        for j, (fam, flab) in enumerate(FAMILIES):
            ax = axes[i][j]
            panel(ax, sw, gate, ds, sub, fam, metric,
                  show_legend=(i == 0 and j == nc - 1))
            if i == 0:
                ax.set_title(flab)
            if j == 0:
                ax.set_ylabel(f"{cfg_label(ds, sub)}\nHits@10")
            if i == nr - 1:
                ax.set_xlabel(r"$\alpha$ (hyperbolic weight)")
    fig.tight_layout()
    save(fig, out_dir, stem)


def fig_lzero(sw, gate, out_dir, stem):
    fig, axes = plt.subplots(1, len(CONFIGS), figsize=(2.5 * len(CONFIGS), 2.2),
                             squeeze=False)
    for j, (ds, sub) in enumerate(CONFIGS):
        ax = axes[0][j]
        panel(ax, sw, gate, ds, sub, "L-zero", "hits10", show_legend=(j == 0))
        n = sw[(sw.dataset == ds) & (sw.subset == sub) & (sw.group == "L-zero")].n.iloc[0]
        ax.set_title(f"{cfg_label(ds, sub)}  L-zero (n={n})")
        ax.set_xlabel(r"$\alpha$")
        if j == 0:
            ax.set_ylabel("Hits@10")
    fig.tight_layout()
    save(fig, out_dir, stem)


def fig_flip(gf, out_dir, stem, metric="hits10", value="mean"):
    nr, nc = len(CONFIGS), len(FAMILIES)
    fig, axes = plt.subplots(nr, nc, figsize=(2.5 * nc, 2.0 * nr), squeeze=False)
    for i, (ds, sub) in enumerate(CONFIGS):
        for j, (fam, flab) in enumerate(FAMILIES):
            ax = axes[i][j]
            for syst, col, mk in (("hard", "#d62728", "s"), ("soft", "#1f77b4", "o")):
                d = gf[(gf.dataset == ds) & (gf.subset == sub) & (gf.family == fam) &
                       (gf.metric == metric) & (gf.system == syst)].sort_values("p")
                ax.errorbar(d.p, d[value], yerr=d.seed_std if value == "mean" else None,
                            fmt=mk + "-", color=col, ms=3.2, lw=1.3, capsize=2,
                            label=f"{syst} routing" if syst == "hard" else "soft mixing")
                if value == "mean":
                    ax.fill_between(d.p, d.boot_lo, d.boot_hi, color=col, alpha=0.13, lw=0)
            if i == 0 and j == nc - 1:
                ax.legend(loc="best", framealpha=0.9)
            if i == 0:
                ax.set_title(flab)
            if j == 0:
                ax.set_ylabel(f"{cfg_label(ds, sub)}\n" +
                              ("Hits@10" if value == "mean" else "retention"))
            if i == nr - 1:
                ax.set_xlabel("gate flip probability $p$")
            if value == "retention":
                ax.axhline(1.0, color="0.4", lw=0.7, ls=":")
            ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    save(fig, out_dir, stem)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default="data_R1/alpha")
    ap.add_argument("--out_dir", default="../reports/phase1")
    args = ap.parse_args()

    ind = Path(args.in_dir)
    out = Path(args.out_dir)
    sw = pd.read_csv(ind / "alpha_sweep.csv")
    gate = pd.read_csv(ind / "gate_alpha.csv")
    gf = pd.read_csv(ind / "gate_flip.csv")

    fig_curves(sw, gate, MAIN_CONFIGS, out, "fig_alpha_curves_main")     # 主文候选
    fig_curves(sw, gate, CONFIGS, out, "fig_alpha_curves_all")           # SM
    fig_curves(sw, gate, CONFIGS, out, "fig_alpha_curves_all_mrr", metric="mrr")  # SM
    fig_lzero(sw, gate, out, "fig_alpha_lzero")                          # 主文候选
    fig_flip(gf, out, "fig_gate_flip")                                   # 主文候选
    fig_flip(gf, out, "fig_gate_flip_retention", value="retention")      # SM


if __name__ == "__main__":
    main()
