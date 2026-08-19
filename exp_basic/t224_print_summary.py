#!/usr/bin/env python
"""T2.24 -- print the decision tables from reports/phase2/ontology_go.csv."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

SRC = Path("CAST_ROOT/reports/phase2/ontology_go.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--metric", default="QH_parent_hits10")
    ap.add_argument("--query_set", default="all_qh")
    args = ap.parse_args()
    df = pd.read_csv(args.src)
    pd.set_option("display.width", 220)

    print("\n=== 1. ontology statistics ===")
    st = df[df.section == "stats"].pivot_table(index="metric", columns="dataset",
                                               values="mean", aggfunc="first")
    keep = ["n_nodes", "n_isa_edges", "n_roots", "n_leaves", "leaf_share", "n_internal",
            "max_depth", "mean_depth", "median_depth", "frac_depth_ge7",
            "avg_branching_all_nodes", "avg_branching_internal", "max_branching",
            "mean_parents", "max_parents", "multi_parent_share",
            "n_cross_namespace_isa_edges", "label_coverage", "def_coverage",
            "syn_coverage", "mean_synonyms", "mean_label_tokens"]
    print(st.reindex(keep)[["hpo", "do", "go"]].to_string(float_format=lambda v: f"{v:,.4f}"))

    print("\n=== 2. Q-H test-query strata (mean over seeds) ===")
    s = df[(df.section == "strata") & (df.metric == "share")]
    print(s.pivot_table(index="dataset", columns="layer", values="mean")
          .reindex(["hpo", "do", "go"])[["L-sub", "L-part", "L-zero"]]
          .to_string(float_format=lambda v: f"{v:.4f}"))
    print("n_qh per seed:",
          df[(df.section == "strata") & (df.metric == "share")]
          .groupby("dataset")["n"].mean().to_dict())

    print("\n=== 3. struct branch (hyem_no_gate) - plain text index (euclid_text) ===")
    print(f"    metric={args.metric}  query_set={args.query_set}  seeds pooled")
    c = df[(df.section == "contrast") & (df.method == "hyem_no_gate-euclid_text")
           & (df.metric == args.metric) & (df.query_set == args.query_set)
           & (df.seed.astype(str) == "pooled")]
    for proto in ("inductive", "full"):
        for layer in ("all", "L-zero"):
            v = c[(c.protocol == proto) & (c.layer == layer)]
            if v.empty:
                continue
            print(f"\n-- protocol={proto}  layer={layer}")
            print(v[["dataset", "geometry", "dim", "n", "mean_a", "mean_b", "diff_mean",
                     "diff_lo", "diff_hi", "p_holm", "reject_holm"]]
                  .sort_values(["dataset", "geometry", "dim"])
                  .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== 4. per-seed sign consistency, L-zero, d=256, inductive ===")
    ps = df[(df.section == "contrast") & (df.method == "hyem_no_gate-euclid_text")
            & (df.metric == args.metric) & (df.query_set == args.query_set)
            & (df.layer == "L-zero") & (df.protocol == "inductive") & (df.dim == 256)
            & (df.seed.astype(str) != "pooled")]
    if not ps.empty:
        g = ps.groupby(["dataset", "geometry"])["diff_mean"]
        out = pd.DataFrame({"per_seed": g.apply(lambda v: ";".join(f"{x:+.4f}" for x in v)),
                            "mean": g.mean(),
                            "n_positive": g.apply(lambda v: int((v > 0).sum())),
                            "n_seeds": g.size()})
        print(out.to_string())


if __name__ == "__main__":
    main()
