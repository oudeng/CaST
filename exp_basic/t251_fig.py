#!/usr/bin/env python
"""T2.5.1 figures.

  fig_routing_stratum        [main]  three ontologies x five systems, Q-H Parent
                                     Hits@10, inductive protocol, d=256, seeds
                                     pooled, `inductive_eval`. The dashed line is
                                     `euclid_text`: a bar above it is a system
                                     that beats a plain text index on the WHOLE
                                     Q-H set, which is the claim the paper needs.
  fig_routing_decomposition  [SM]    capture vs leakage per ontology, and the
                                     oracle -> post-hoc-best-threshold ->
                                     val-frozen-threshold ladder.
  fig_routing_roc            [SM]    the discriminator's operating point against
                                     the true stratum; the material for R2-5.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("CAST_ROOT/reports/phase2_5")
ROUT = Path("CAST_ROOT/code_HyEm/data_R1/routing")
DS = [("hpo", "HPO"), ("do", "DO"), ("go", "GO")]
SYS = [("euclid_text", "text index", "#7f7f7f"),
       ("quam_soft", "QuAM, gate $\\alpha$", "#d62728"),
       ("alpha_const", "const $\\alpha$, no routing", "#ff7f0e"),
       ("feasible_hard", "routed hard, gate $\\alpha$", "#9467bd"),
       ("feasible_two_level", "routed hard, tuned", "#1f77b4"),
       ("feasible_linear", "routed soft, linear $p$", "#17becf"),
       ("oracle_hard", "ORACLE, gate $\\alpha$", "#8c564b"),
       ("oracle_two_level", "ORACLE, tuned", "#2ca02c")]
PROTO, DIM, QSET, METRIC = "inductive", 256, "inductive_eval", "QH_parent_hits10"

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}")
    plt.close(fig)
    print(f"wrote {OUT/stem}.pdf / .png")


def fig_main(df):
    r = df[(df.section == "system") & (df.metric == METRIC) & (df.query_set == QSET)
           & (df.protocol == PROTO) & (df.dim == DIM) & (df.seed == "pooled")
           & (df.layer == "all")]
    c = df[(df.section == "contrast") & (df.metric == METRIC) & (df.query_set == QSET)
           & (df.protocol == PROTO) & (df.dim == DIM) & (df.seed == "pooled")
           & (df.layer == "all")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0))
    for ax, (ds, name) in zip(axes, DS):
        sub = r[r.dataset == ds]
        if sub.empty:
            ax.set_visible(False)
            continue
        base = float(sub[sub.system == "euclid_text"]["mean"].iloc[0])
        for i, (s, lab, col) in enumerate(SYS):
            row = sub[sub.system == s]
            if row.empty:
                continue
            m, lo, hi = float(row["mean"].iloc[0]), float(row["lo"].iloc[0]), float(row["hi"].iloc[0])
            ax.bar(i, m, color=col, width=0.68,
                   edgecolor="black", linewidth=0.4 if s != "euclid_text" else 0.0)
            ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor="black",
                        elinewidth=0.8, capsize=2)
            cr = c[(c.dataset == ds) & (c.system == f"{s}-euclid_text")]
            if not cr.empty and s != "euclid_text":
                d = float(cr["diff_mean"].iloc[0])
                star = "*" if bool(cr["reject_holm"].iloc[0]) else ""
                ax.text(i, hi + 0.010, f"{d:+.3f}{star}", ha="center", va="bottom",
                        fontsize=5.8, rotation=90,
                        color="black" if d >= 0 else "#b22222")
        ax.axhline(base, ls="--", lw=0.8, color="#7f7f7f")
        ac = sub[sub.system == "alpha_const"]
        if not ac.empty:
            ax.axhline(float(ac["mean"].iloc[0]), ls=":", lw=0.8, color="#ff7f0e")
        n = int(sub["n"].iloc[0])
        ax.set_title(f"{name}  (n={n})")
        ax.set_xticks(range(len(SYS)))
        ax.set_xticklabels([s[1] for s in SYS], rotation=42, ha="right", fontsize=6.0)
        ax.set_ylim(0, max(0.55, float(sub["hi"].max()) * 1.34))
        ax.grid(axis="y", lw=0.3, alpha=0.5)
    axes[0].set_ylabel("Q-H Parent Hits@10")
    fig.suptitle("Stratum-aware routing, inductive protocol, d=256, 3 seeds pooled.  "
                 "Grey dashed = plain text index, orange dotted = tuned constant "
                 "$\\alpha$;\nnumbers are the paired difference vs the text index "
                 "(* = Holm-corrected rejection).", y=1.10, fontsize=7.5)
    save(fig, "fig_routing_stratum")


def fig_decomp(dc):
    """capture / leakage against both references, Q-H Parent Hits@10."""
    order = ["quam_soft", "alpha_const", "feasible_hard", "feasible_two_level",
             "feasible_linear", "oracle_hard", "oracle_two_level"]
    lab = {"quam_soft": "QuAM, gate $\\alpha$", "alpha_const": "const $\\alpha$",
           "feasible_hard": "hard, gate $\\alpha$", "feasible_two_level": "hard, tuned",
           "feasible_linear": "soft, linear $p$", "oracle_hard": "ORACLE, gate $\\alpha$",
           "oracle_two_level": "ORACLE, tuned"}
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), sharey="row")
    for row, ref in enumerate(["euclid_text", "alpha_const"]):
        q = dc[(dc.query_set == QSET) & (dc.protocol == PROTO) & (dc.dim == DIM)
               & (dc.seed == "pooled") & (dc.reference == ref)]
        for ax, (ds, name) in zip(axes[row], DS):
            sub = q[q.dataset == ds].set_index("system")
            keep = [s_ for s_ in order if s_ in sub.index]
            y = np.arange(len(keep))
            cap = [float(sub.loc[s_, "capture"]) for s_ in keep]
            leak = [-float(sub.loc[s_, "leakage"]) for s_ in keep]
            tot = [float(sub.loc[s_, "total"]) for s_ in keep]
            lo = [float(sub.loc[s_, "total_lo"]) for s_ in keep]
            hi = [float(sub.loc[s_, "total_hi"]) for s_ in keep]
            ax.barh(y, cap, color="#2ca02c", height=0.5, label="from L-zero (capture)")
            ax.barh(y, leak, left=cap, color="#d62728", height=0.5,
                    label="from L-sub / L-part ($-$leakage)")
            ax.errorbar(tot, y, xerr=[np.array(tot) - np.array(lo),
                                      np.array(hi) - np.array(tot)],
                        fmt="kd", ms=3.5, elinewidth=0.7, capsize=1.5, label="total")
            ax.axvline(0, color="black", lw=0.7)
            ax.set_yticks(y)
            ax.set_yticklabels([lab[s_] for s_ in keep], fontsize=5.6)
            pstar = float(sub["break_even_precision_matched"].iloc[0])
            pr = sub.loc["feasible_two_level", "route_precision"]
            ax.set_title(f"{name} | ref={ref}\n$P^*$={pstar:.2f}, routed precision={float(pr):.2f}",
                         fontsize=6.4)
            ax.grid(axis="x", lw=0.3, alpha=0.5)
            ax.tick_params(axis="x", labelsize=6)
    for ax in axes[1]:
        ax.set_xlabel("Q-H Parent Hits@10 vs reference", fontsize=6.5)
    axes[0][0].legend(loc="lower left", fontsize=5.0, framealpha=0.95)
    fig.suptitle("total = capture - leakage (an identity). Top row: is the system better than a "
                 "text index?\nBottom row: does the stratum judgement add anything over one "
                 "tuned constant $\\alpha$?", y=1.03, fontsize=7.2)
    fig.tight_layout()
    save(fig, "fig_routing_decomposition")


def fig_roc():
    from sklearn.metrics import roc_curve
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.3))
    for ax, (ds, name) in zip(axes, DS):
        for seed, style in zip((0, 1, 2), ("-", "--", ":")):
            f = ROUT / "disc" / f"p_{ds}_{PROTO}_s{seed}.csv"
            if not f.exists():
                continue
            d = pd.read_csv(f)
            d = d[d.split == "test"]
            fpr, tpr, _ = roc_curve(d["y_lzero"], d["p_logreg"])
            from sklearn.metrics import roc_auc_score
            a = roc_auc_score(d["y_lzero"], d["p_logreg"])
            ax.plot(fpr, tpr, style, lw=1.0, color="#1f77b4", label=f"s{seed} AUC={a:.3f}")
        ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.7)
        ax.set_title(name); ax.set_xlabel("FPR"); ax.legend(loc="lower right", fontsize=5.5)
        ax.grid(lw=0.3, alpha=0.5)
    axes[0].set_ylabel("TPR (true L-zero)")
    fig.suptitle("Query-time L-zero discriminator vs the true stratum (test split)", y=1.06)
    save(fig, "fig_routing_discriminator_roc")


def main():
    df = pd.read_csv(OUT / "routing_stratum.csv")
    fig_main(df)
    dc = OUT / "routing_decomposition.csv"
    if dc.exists():
        fig_decomp(pd.read_csv(dc))
    fig_roc()


if __name__ == "__main__":
    main()
