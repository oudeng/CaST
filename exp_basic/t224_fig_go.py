#!/usr/bin/env python
"""T2.24 figures: Gene Ontology placed beside HPO and DO on the capacity curve.

Reads reports/phase2/ontology_go.csv (written by t224_aggregate_go.py).

  fig_ontology_go_capacity   [main]  2 rows (layer ALL / L-zero) x 3 columns
                                     (HPO / DO / GO), protocol = inductive,
                                     Q-H Parent Hits@10. Solid lines are the
                                     PURE structural branch `hyem_no_gate` in
                                     both geometries; the dashed grey line is
                                     the plain text index `euclid_text`, which
                                     does not depend on d. The question the
                                     paper asks -- "does the structural branch
                                     cross the text line, and only on L-zero,
                                     and only at large d" -- is read off as
                                     whether a solid line ends above the dashed
                                     one in the bottom row and below it in the
                                     top row.

  fig_ontology_go_margin     [SM]    the same thing as a margin
                                     (struct - text), all four strata.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC = Path("CAST_ROOT/reports/phase2/ontology_go.csv")
OUT = Path("CAST_ROOT/reports/phase2")
DS = [("hpo", "HPO (19,408 nodes, 1 root)"),
      ("do", "DO (12,001, 1 root)"),
      ("go", "GO (38,245, 3 roots)")]
GEOMS = [("lorentz", "structural branch, hyperbolic", "#1f77b4", "o"),
         ("euclidean", "structural branch, Euclidean twin", "#d62728", "s")]
PROTO = "inductive"
METRIC = "QH_parent_hits10"
QSET = "all_qh"

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}")
    plt.close(fig)
    print(f"wrote {OUT/stem}.pdf / .png")


def load():
    df = pd.read_csv(SRC)
    r = df[(df.section == "result") & (df.metric == METRIC) & (df.query_set == QSET)
           & (df.protocol == PROTO)].copy()
    r["dim"] = r["dim"].astype(int)
    return r


def series(r, ds, method, geom, layer):
    d = r[(r.dataset == ds) & (r.method == method) & (r.geometry == geom)
          & (r.layer == layer)]
    if d.empty:
        return None
    g = d.groupby("dim")["mean"]
    x = np.array(sorted(g.groups))
    return x, g.mean().reindex(x).to_numpy(), np.nan_to_num(g.std(ddof=1).reindex(x).to_numpy()), d


def fig_capacity(r):
    rows = ["all", "L-zero"]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True)
    for i, layer in enumerate(rows):
        for j, (ds, title) in enumerate(DS):
            ax = axes[i, j]
            for geom, label, color, marker in GEOMS:
                s = series(r, ds, "hyem_no_gate", geom, layer)
                if s is None:
                    continue
                x, m, sd, d = s
                ax.plot(x, m, "-", color=color, marker=marker, ms=3.6, lw=1.5,
                        label=label if (i == 0 and j == 0) else None)
                ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.14, lw=0)
                ax.plot(d["dim"], d["mean"], ls="", marker=".", ms=2.2, color=color, alpha=0.5)
            t = series(r, ds, "euclid_text", "lorentz", layer)
            if t is not None:
                ax.axhline(float(np.mean(t[1])), ls="--", lw=1.2, color="0.35",
                           label="plain text index (d-independent)" if (i == 0 and j == 0) else None)
            ax.set_xscale("log", base=2)
            ax.set_xticks([32, 256])
            ax.set_xticklabels(["32", "256"])
            ax.grid(alpha=0.25, lw=0.5)
            if i == 0:
                ax.set_title(title)
            if j == 0:
                ax.set_ylabel(("ALL strata" if layer == "all" else "L-zero stratum")
                              + "\nQ-H Parent Hits@10")
            if i == 1:
                ax.set_xlabel("embedding dimension d")
    fig.legend(loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.045))
    fig.suptitle("Structural branch vs plain text index, full ontology, inductive protocol, 3 seeds",
                 y=1.005, fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig_ontology_go_capacity")


def fig_margin(r):
    layers = ["all", "L-sub", "L-part", "L-zero"]
    fig, axes = plt.subplots(1, 4, figsize=(7.6, 2.3), sharex=True, sharey=True)
    colors = {"hpo": "#4c72b0", "do": "#dd8452", "go": "#55a868"}
    for ax, layer in zip(axes, layers):
        for ds, _ in DS:
            for geom, ls in (("lorentz", "-"), ("euclidean", "--")):
                s = series(r, ds, "hyem_no_gate", geom, layer)
                t = series(r, ds, "euclid_text", geom, layer)
                if s is None or t is None:
                    continue
                x, m, _, _ = s
                tm = pd.Series(t[1], index=t[0]).reindex(x).to_numpy()
                ax.plot(x, m - tm, ls, color=colors[ds], marker="o" if geom == "lorentz" else "s",
                        ms=3.2, lw=1.3,
                        label=f"{ds.upper()} {'hyp' if geom == 'lorentz' else 'euc'}"
                        if layer == "all" else None)
        ax.axhline(0, color="0.2", lw=0.9)
        ax.set_xscale("log", base=2)
        ax.set_xticks([32, 256]); ax.set_xticklabels(["32", "256"])
        ax.set_title(layer if layer != "all" else "ALL")
        ax.grid(alpha=0.25, lw=0.5)
        ax.set_xlabel("d")
    axes[0].set_ylabel("struct - text\nQ-H Parent Hits@10")
    fig.legend(loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.20))
    fig.tight_layout()
    save(fig, "fig_ontology_go_margin")


def main():
    r = load()
    fig_capacity(r)
    fig_margin(r)


if __name__ == "__main__":
    main()
