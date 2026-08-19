#!/usr/bin/env python
"""Print the T2.15 headline tables in a form ready to paste into the report."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

pd.set_option("display.width", 240)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 400)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="CAST_ROOT/reports/phase2")
    args = ap.parse_args()
    d = Path(args.dir)

    st = pd.read_csv(d / "fullscale_stats.csv")
    print("\n########## 1. dataset statistics (mean over seeds) ##########")
    cols = ["n_nodes", "n_edges", "max_depth", "mean_depth", "frac_depth_ge7",
            "multi_parent_share", "n_qh_test", "share_L-sub", "share_L-part",
            "share_L-zero", "inductive_drop_rate", "frac_edges_child_test"]
    print(st.groupby(["dataset", "scale"])[cols].mean().round(4))

    res = pd.read_csv(d / "fullscale_results.csv")
    agg = pd.read_csv(d / "fullscale_seedagg.csv")

    print("\n########## 2. Q-H Parent Hits@10, hyem_no_gate, inductive_eval ##########")
    a = agg[(agg.metric == "QH_parent_hits10") & (agg.query_set == "inductive_eval")
            & (agg.method == "hyem_no_gate")]
    print(a.pivot_table(index=["dataset", "scale", "protocol", "dim", "geometry"],
                        columns="layer", values="mean_over_seeds").round(3))

    print("\n########## 2b. same, std over seeds ##########")
    print(a.pivot_table(index=["dataset", "scale", "protocol", "dim", "geometry"],
                        columns="layer", values="std_over_seeds").round(3))

    print("\n########## 2c. euclid_text yardstick (ALL layer) ##########")
    y = agg[(agg.metric == "QH_parent_hits10") & (agg.query_set == "inductive_eval")
            & (agg.method == "euclid_text") & (agg.layer == "all")
            & (agg.geometry == "lorentz") & (agg.dim == 32)]
    print(y[["dataset", "scale", "protocol", "mean_over_seeds", "std_over_seeds",
             "n_queries_mean"]].round(4).to_string(index=False))

    t = pd.read_csv(d / "fullscale_tests.csv")
    print("\n########## 3. S3: lorentz - euclidean (pooled over seeds) ##########")
    s3 = t[(t.family == "S3_geometry") & (t.metric == "QH_parent_hits10")
           & (t.seed.astype(str) == "pooled")]
    print(s3[["scale", "dataset", "protocol", "dim", "method", "n", "mean_a", "mean_b",
              "diff_mean", "diff_lo", "diff_hi", "p_value", "p_holm", "reject_holm"]]
          .round(4).to_string(index=False))

    print("\n########## 3b. S3 per seed (d=256, inductive) ##########")
    s3s = t[(t.family == "S3_geometry") & (t.metric == "QH_parent_hits10")
            & (t.protocol == "inductive") & (t.dim == 256)]
    print(s3s[["scale", "dataset", "seed", "method", "n", "mean_a", "mean_b",
               "diff_mean", "diff_lo", "diff_hi", "p_value", "p_holm", "reject_holm"]]
          .round(4).to_string(index=False))

    print("\n########## 3c. S3 seed-consistency summary ##########")
    ps = pd.read_csv(d / "fullscale_s3_perseed.csv")
    ps = ps[(ps.metric == "QH_parent_hits10") & (ps.method == "hyem_no_gate")]
    print(ps[["scale", "dataset", "protocol", "dim", "diff_per_seed", "diff_seedmean",
              "diff_seedstd", "n_seeds_positive", "sign_consistent",
              "n_seeds_CI_excludes_zero", "pooled_diff", "pooled_lo", "pooled_hi",
              "pooled_p_holm"]].round(4).to_string(index=False))

    print("\n########## 4. M2: d256 - d32 and retention ##########")
    m2 = t[(t.family == "M2_dim") & (t.metric == "QH_parent_hits10")
           & (t.seed.astype(str) == "pooled")]
    print(m2[["scale", "dataset", "geometry", "protocol", "method", "n", "mean_a", "mean_b",
              "diff_mean", "diff_lo", "diff_hi", "p_value", "p_holm", "reject_holm"]]
          .round(4).to_string(index=False))
    r = pd.read_csv(d / "fullscale_retention.csv")
    r = r[(r.metric == "QH_parent_hits10") & (r.seed.astype(str) == "pooled")]
    print(r[["scale", "dataset", "geometry", "method", "protocol", "gain_full",
             "gain_protocol", "retention"]].round(4).to_string(index=False))
    rs = pd.read_csv(d / "fullscale_retention.csv")
    rs = rs[(rs.metric == "QH_parent_hits10") & (rs.seed.astype(str) != "pooled")
            & (rs.method == "hyem_no_gate")]
    print("\n-- retention per seed (hyem_no_gate) --")
    print(rs.pivot_table(index=["scale", "dataset", "geometry", "protocol"],
                         columns="seed", values="retention").round(3))

    print("\n########## 5. scale: full vs 5k ##########")
    sc = pd.read_csv(d / "fullscale_scale_compare.csv")
    sc = sc[(sc.metric == "QH_parent_hits10") & (sc.method.isin(["hyem_no_gate", "euclid_text"]))]
    print(sc[["dataset", "geometry", "protocol", "dim", "method", "mean_full", "mean_5k",
              "diff_mean", "diff_lo", "diff_hi"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
