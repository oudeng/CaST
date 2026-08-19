#!/usr/bin/env python
"""T2.18 figures: the four-family capacity curve at FULL ontology scale.

Reads reports/phase2/fullscale_capacity_curve.csv (tidy long, one row per seed)
and writes PDF+PNG into reports/phase2/.

  fig_fullscale_capacity        [main]  2x2 = dataset x protocol, full scale,
                                        Q-H Parent Hits@10, layer ALL
  fig_fullscale_capacity_scale  [SM]    the same four families, 5k (dashed) vs
                                        full (solid) -- the collapse question
  fig_fullscale_capacity_lzero  [SM]    layer = L-zero
  fig_fullscale_capacity_mrr    [SM]    Q-H Parent MRR
  fig_fullscale_geometry_gap    [SM]    lorentz - Euclidean twin vs d, with the
                                        per-seed points -- where the sign flips

Solid lines are the PURE structural branch (`hyem_no_gate`), which is what the
family comparison is about. Points are the mean over 3 seeds, the band is
+/-1 seed std, faint dots are the individual seeds.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC = Path("../reports/phase2/fullscale_capacity_curve.csv")
OUT = Path("../reports/phase2")
DIMS = [32, 64, 128, 256]
PANELS = [("hpo", "full"), ("do", "full"), ("hpo", "inductive"), ("do", "inductive")]
FAMS = [("margin_lorentz", "margin-ranking, hyperbolic (paper)", "#1f77b4", "o", "-"),
        ("margin_euclid", "margin-ranking, Euclidean twin", "#d62728", "s", "-"),
        ("rwalk", "random walk + SGNS (untuned DeepWalk)", "#2ca02c", "^", "-"),
        ("transe_kg", "TransE-style euclid_kg", "#9467bd", "D", "--")]

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def sel(df, **kw):
    d = df
    for k, v in kw.items():
        d = d[d[k] == v]
    return d


def curve(df, fam, ds, scale, proto, metric, layer):
    d = sel(df, family=fam, dataset=ds, scale=scale, protocol=proto,
            metric=metric, layer=layer, method="hyem_no_gate", query_set="all_qh")
    if d.empty:
        return None
    g = d.groupby("dim")["mean"]
    x = np.array(sorted(g.groups))
    return x, g.mean().reindex(x).to_numpy(), \
        np.nan_to_num(g.std(ddof=1).reindex(x).to_numpy()), d


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}")
    plt.close(fig)
    print(f"wrote {OUT/stem}.pdf / .png")


def panel_grid(df, layer, metric, ylab, stem, suptitle, scales=("full",)):
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.9), sharex=True, sharey=False)
    for ax, (ds, proto) in zip(axes.ravel(), PANELS):
        ymax = 0.0
        for fam, label, color, marker, ls in FAMS:
            for scale in scales:
                c = curve(df, fam, ds, scale, proto, metric, layer)
                if c is None:
                    continue
                x, m, s, d = c
                style = ls if scale == "full" else ":"
                alpha = 1.0 if scale == "full" else 0.55
                lab = label if scale == scales[0] else None
                ax.plot(x, m, style, color=color, marker=marker, ms=3.4, lw=1.4,
                        alpha=alpha, label=lab)
                ymax = max(ymax, float(np.nanmax(m + s)))
                if scale == "full":
                    ax.fill_between(x, m - s, m + s, color=color, alpha=0.13, lw=0)
                    ax.plot(d["dim"], d["mean"], ls="", marker=".", ms=2.2,
                            color=color, alpha=0.5)
        for scale in scales:
            b = sel(df, family="text_baseline", dataset=ds, scale=scale, protocol=proto,
                    layer=layer, metric=metric, query_set="all_qh")
            if b.empty:
                continue
            y = float(b["mean"].mean())
            ax.axhline(y, color="0.35", ls="--" if scale == "full" else ":", lw=1.0)
            ax.text(33, y + 0.006,
                    f"text-only baseline ({scale}) {y:.3f}", color="0.3", fontsize=5.8)
            ymax = max(ymax, y)
        ax.set_xscale("log", base=2)
        ax.set_xticks(DIMS); ax.set_xticklabels([str(d) for d in DIMS])
        ax.set_title(f"{ds.upper()}-full / {proto}")
        ax.grid(alpha=0.25, lw=0.5)
        ax.set_ylim(0, ymax * 1.16)
    for ax in axes[1]:
        ax.set_xlabel("embedding dimension $d$")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylab)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(suptitle, fontsize=7.5, y=1.005)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.005))
    save(fig, stem)


def geometry_gap(df):
    """lorentz - Euclidean twin, per d, with the per-seed points."""
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7), sharey=True)
    for ax, ds in zip(axes, ["hpo", "do"]):
        for proto, color, marker in [("full", "#1f77b4", "o"),
                                     ("inductive", "#d62728", "s")]:
            xs, ms, pts = [], [], []
            for d in DIMS:
                a = sel(df, family="margin_lorentz", dataset=ds, scale="full",
                        protocol=proto, dim=d, layer="all", method="hyem_no_gate",
                        metric="QH_parent_hits10", query_set="all_qh")
                b = sel(df, family="margin_euclid", dataset=ds, scale="full",
                        protocol=proto, dim=d, layer="all", method="hyem_no_gate",
                        metric="QH_parent_hits10", query_set="all_qh")
                if a.empty or b.empty:
                    continue
                a = a.set_index("seed")["mean"]; b = b.set_index("seed")["mean"]
                common = sorted(set(a.index) & set(b.index))
                diff = np.array([a[s] - b[s] for s in common])
                xs.append(d); ms.append(diff.mean())
                pts.extend([(d, v) for v in diff])
            if not xs:
                continue
            ax.plot(xs, ms, "-", color=color, marker=marker, ms=4, lw=1.5,
                    label=f"{proto}")
            if pts:
                px, py = zip(*pts)
                ax.plot(px, py, ls="", marker=".", ms=3, color=color, alpha=0.55)
        ax.axhline(0, color="0.2", lw=0.9)
        ax.set_xscale("log", base=2)
        ax.set_xticks(DIMS); ax.set_xticklabels([str(d) for d in DIMS])
        ax.set_title(f"{ds.upper()}-full")
        ax.set_xlabel("embedding dimension $d$")
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel("hyperbolic $-$ Euclidean twin\n(Q-H Parent Hits@10)")
    axes[0].legend(frameon=False, loc="best")
    fig.suptitle("full ontology, structural branch, layer ALL; dots = individual seeds",
                 fontsize=7.5, y=1.02)
    fig.tight_layout()
    save(fig, "fig_fullscale_geometry_gap")


def main() -> None:
    df = pd.read_csv(SRC)
    panel_grid(df, "all", "QH_parent_hits10", "Q-H Parent Hits@10",
               "fig_fullscale_capacity",
               "FULL ontology, structural branch (hyem_no_gate), layer = ALL;  "
               "mean of 3 seeds, band = $\\pm$1 seed std")
    panel_grid(df, "all", "QH_parent_hits10", "Q-H Parent Hits@10",
               "fig_fullscale_capacity_scale",
               "solid = full ontology, dotted = 5k subset;  structural branch, layer = ALL",
               scales=("full", "5k"))
    panel_grid(df, "L-zero", "QH_parent_hits10", "Q-H Parent Hits@10 (L-zero)",
               "fig_fullscale_capacity_lzero",
               "FULL ontology, structural branch, layer = L-zero "
               "(no lexical overlap with any gold parent)")
    panel_grid(df, "all", "QH_parent_mrr", "Q-H Parent MRR",
               "fig_fullscale_capacity_mrr",
               "FULL ontology, structural branch, layer = ALL")
    geometry_gap(df)


if __name__ == "__main__":
    main()
