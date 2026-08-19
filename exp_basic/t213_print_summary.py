#!/usr/bin/env python
"""Print the numbers that go into BLOCK_A_PRIME.md. Reads only the CSVs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

pd.set_option("display.width", 200)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report_dir", default="../reports/phase2")
    ap.add_argument("--layer", default="all")
    a = ap.parse_args()
    rd = Path(a.report_dir)

    lev = pd.read_csv(rd / "geometry_control_protocols.csv")
    tst = pd.read_csv(rd / "geometry_control_protocols_tests.csv")

    print("=" * 100)
    print("1. LEVELS  Q-H Parent Hits@10, inductive_eval, layer=%s" % a.layer)
    q = lev[(lev.metric == "QH_parent_hits10") & (lev.layer == a.layer)
            & (lev.query_set == "inductive_eval")
            & (lev.method.isin(["hyem_soft", "hyem_no_gate", "euclid_text"]))]
    print(q.pivot_table(index=["dataset", "protocol", "dim"],
                        columns=["method", "geometry"], values="mean").round(3).to_string())

    print("\n" + "=" * 100)
    print("2. PRIMARY FAMILY (pre-registered decision cell)")
    p = tst[tst.family == "P_primary"]
    print(p[["dataset", "protocol", "dim", "method", "n", "mean_a", "mean_b", "diff_mean",
             "diff_lo", "diff_hi", "p_value", "p_holm", "reject_holm_0.05"]].round(4).to_string(index=False))

    print("\n" + "=" * 100)
    print("3. GEOMETRY CONTRAST, main family (head methods, layer=all, hits@10)")
    g = tst[tst.family.isin(["P_primary", "S_geometry_main"])]
    print(g[["dataset", "protocol", "dim", "method", "diff_mean", "diff_lo", "diff_hi",
             "p_holm", "reject_holm_0.05"]].sort_values(
        ["dataset", "method", "protocol", "dim"]).round(4).to_string(index=False))

    print("\n" + "=" * 100)
    print("4. EACH GEOMETRY vs euclid_text  (T_vs_text_main; layer=all, hits@10)")
    t = tst[tst.family == "T_vs_text_main"]
    print(t[["dataset", "geometry", "protocol", "dim", "method", "mean_a", "mean_b",
             "diff_mean", "diff_lo", "diff_hi", "p_holm", "reject_holm_0.05"]].sort_values(
        ["dataset", "method", "protocol", "dim", "geometry"]).round(4).to_string(index=False))

    print("\n" + "=" * 100)
    print("5. L-zero stratum, geometry contrast and vs-text (d=256)")
    lz = tst[(tst.layer == "L-zero") & (tst.dim == 256) & (tst.metric == "QH_parent_hits10")]
    print(lz[["family", "dataset", "geometry", "protocol", "method", "n", "mean_a", "mean_b",
              "diff_mean", "diff_lo", "diff_hi", "p_holm", "reject_holm_0.05"]].sort_values(
        ["family", "dataset", "protocol"]).round(4).to_string(index=False))

    v = rd / "t213_verdict_seed0.json"
    if v.exists():
        print("\n" + "=" * 100)
        print("6. SEED-0 VERDICT")
        print(json.dumps(json.loads(v.read_text()), indent=2))

    ms = rd / "multiseed_robustness.csv"
    if ms.exists():
        df = pd.read_csv(ms)
        print("\n" + "=" * 100)
        print("7. MULTI-SEED: decisive contrast (geom_diff, inductive, d=256, hyem_soft)")
        d = df[(df.quantity == "geom_diff") & (df.protocol == "inductive") & (df.dim == 256)
               & (df.method == "hyem_soft") & (df.layer == "all")
               & (df.metric == "QH_parent_hits10")]
        print(d[d.scope == "per_seed"][["dataset", "subset_seed", "train_seed", "value",
                                        "lo", "hi", "p_value", "n"]].sort_values(
            ["dataset", "subset_seed", "train_seed"]).round(4).to_string(index=False))
        print()
        print(d[d.scope != "per_seed"][["dataset", "scope", "n_seeds", "mean", "std", "min",
                                        "max", "ci_lo", "ci_hi", "std_subset_seed",
                                        "std_train_seed", "var_frac_subset_seed"]].round(4)
              .to_string(index=False))

        print("\n" + "=" * 100)
        print("8. MULTI-SEED: M2 retention (all_qh, lorentz)")
        r = df[(df.quantity == "retention") & (df.geometry == "lorentz")
               & (df.query_set == "all_qh")]
        print(r[r.scope != "per_seed"][["dataset", "method", "protocol", "scope", "n_seeds",
                                        "mean", "std", "min", "max", "ci_lo", "ci_hi",
                                        "std_subset_seed", "std_train_seed",
                                        "var_frac_subset_seed"]].sort_values(
            ["dataset", "method", "protocol", "scope"]).round(3).to_string(index=False))

    vj = rd / "t214_verdict.json"
    if vj.exists():
        print("\n" + "=" * 100)
        print("9. T2.14 VERDICT")
        j = json.loads(vj.read_text())
        print(json.dumps({k: j[k] for k in ("branch_per_seed_config", "subset_seed_arm",
                                            "train_seed_arm", "distinct_branches", "stable",
                                            "fallback_applied", "final_branch")}, indent=2))


if __name__ == "__main__":
    main()
