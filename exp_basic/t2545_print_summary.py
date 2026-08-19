#!/usr/bin/env python
"""T2.5.4 / T2.5.5 -- render the tables that go into go_capacity_threshold.md.

Pure formatting over the two CSVs, so every number in the report is traceable to
a row of reports/phase2_5/{seeds5_topup,go_capacity_threshold}.csv and nothing is
retyped by hand.

Usage: python exp_basic/t2545_print_summary.py [--rule adaptive@0.02]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REP = Path("CAST_ROOT/reports/phase2_5")
NAME = {"hpo": "HPO", "do": "DO", "go": "GO"}


def fmt(m, lo, hi, digits=3):
    if any(pd.isna(v) for v in (m, lo, hi)):
        return "--"
    return f"{m:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def sec(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", default="adaptive@0.02")
    ap.add_argument("--protocol", default="inductive")
    ap.add_argument("--qset", default="all_qh")
    a = ap.parse_args()
    RID, PROTO, QSET = a.rule, a.protocol, a.qset
    MET = "QH_parent_hits10"

    f1 = REP / "seeds5_topup.csv"
    if f1.exists():
        df = pd.read_csv(f1)
        base = ((df.rule_id == RID) & (df.protocol == PROTO)
                & (df.metric == MET) & (df.query_set == QSET))

        sec("T1  L-zero margin over euclid_text, per seed (per-query paired, Holm)")
        t = df[base & (df.section == "contrast") & (df.layer == "L-zero")
               & (df.seed_arm == "diagonal")
               & df.system.isin(["margin_lorentz-euclid_text",
                                 "margin_euclid-euclid_text"])].copy()
        if len(t):
            t["effect"] = [fmt(r["mean"], r["lo"], r["hi"]) for _, r in t.iterrows()]
            print(t[["ontology", "system", "seed_group", "n", "effect", "mean_a",
                     "mean_b", "p_value", "p_holm", "reject_holm",
                     "p_holm_within_ontology", "reject_holm_within_ontology"]]
                  .to_string(index=False, float_format=lambda v: f"{v:.4g}"))

        sec("T2  seed-level aggregate (mean +/- std over seeds, CI over seeds)")
        t = df[base & (df.section == "seed_agg") & (df.layer == "L-zero")
               & df.system.isin(["margin_lorentz-euclid_text",
                                 "margin_euclid-euclid_text"])].copy()
        if len(t):
            t["effect"] = [fmt(r["mean"], r["lo"], r["hi"]) for _, r in t.iterrows()]
            print(t[["ontology", "system", "seed_arm", "n", "effect", "std",
                     "n_positive", "spread", "per_seed_values"]]
                  .to_string(index=False, float_format=lambda v: f"{v:.4g}"))

        sec("T3  variance decomposition of the L-zero margin")
        t = df[base & (df.section == "variance") & (df.layer == "L-zero")
               & df.system.isin(["margin_lorentz-euclid_text",
                                 "margin_euclid-euclid_text"])]
        if len(t):
            print(t[["ontology", "system", "std_subset_seed", "std_train_seed",
                     "subset_variance_share", "std_diagonal"]]
                  .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

        sec("T3b variance decomposition of the LEVELS (layer=all)")
        t = df[(df.rule_id == RID) & (df.protocol == PROTO) & (df.metric == MET)
               & (df.query_set == QSET) & (df.section == "variance_level")
               & (df.layer == "all")]
        if len(t):
            print(t[["ontology", "system", "std_subset_seed", "std_train_seed",
                     "subset_variance_share", "std_diagonal"]]
                  .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

        sec("T4  collapse check: lorentz / euclid-twin structural level (layer=all)")
        t = df[df.section == "collapse_check"]
        if len(t):
            print(t[["ontology", "protocol", "seed_group", "mean_a", "mean_b", "mean",
                     "collapse_flag"]].sort_values(["ontology", "protocol", "seed_group"])
                  .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

        sec("T5  device check (CPU rerun minus GPU original, same seed)")
        t = df[df.section == "device_check"]
        if len(t):
            print(t.groupby(["ontology", "system", "metric"])[["mean", "max_abs_diff"]]
                  .agg(["mean", "max"]).to_string(float_format=lambda v: f"{v:.5f}"))

        sec("T6  L-zero stratum share and text baseline height (5 seeds)")
        s = df[(df.section == "share") & (df.rule_id == RID) & (df.layer == "L-zero")]
        if len(s):
            print(s.groupby("ontology")["mean"].agg(["mean", "std", "count"])
                  .to_string(float_format=lambda v: f"{v:.4f}"))
        b = df[base & (df.section == "level") & (df.layer == "L-zero")
               & (df.system == "euclid_text") & (df.seed_arm == "diagonal")]
        if len(b):
            print("\ntext baseline on L-zero, per ontology (5 diagonal seeds):")
            print(b.groupby("ontology")["mean"].agg(["mean", "std", "count"])
                  .to_string(float_format=lambda v: f"{v:.4f}"))

    f2 = REP / "go_capacity_threshold.csv"
    if f2.exists():
        dg = pd.read_csv(f2)
        sec("T7  L-zero text baseline height per (ontology, scale)")
        t = dg[(dg.section == "baseline") & (dg.rule_id == RID)]
        if len(t):
            print(t[["ontology", "scale", "n", "mean", "lo", "hi", "std_across_cells",
                     "n_cells"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

        sec("T8  L-zero margin by d (seed mean of the per-seed per-query margin)")
        t = dg[(dg.section == "margin_agg") & (dg.rule_id == RID)]
        if len(t):
            for sysname in sorted(t.system.unique()):
                print(f"\n-- {sysname}")
                p = t[t.system == sysname].pivot_table(index=["ontology", "scale"],
                                                       columns="dim", values="mean")
                print(p.to_string(float_format=lambda v: f"{v:+.3f}"))
                q = t[t.system == sysname].pivot_table(
                    index=["ontology", "scale"], columns="dim",
                    values="n_holm_significant_positive")
                print("  (# seeds Holm-significant positive)")
                print(q.to_string(float_format=lambda v: f"{v:.0f}"))

        sec("T9  the six points")
        t = dg[(dg.section == "threshold") & (dg.rule_id == RID)]
        if len(t):
            print(t[["ontology", "scale", "system", "baseline_lzero", "baseline_lo",
                     "baseline_hi", "d_min_point", "d_min_sig", "n_seeds"]]
                  .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

        sec("T10 relation: ordering / monotonicity")
        t = dg[dg.section == "relation"]
        if len(t):
            print(t[["rule_id", "system", "threshold_kind", "n", "spearman_rho",
                     "permutation_p", "ols_log2d_slope", "ols_log2d_r2", "points"]]
                  .to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
