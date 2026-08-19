#!/usr/bin/env python
"""T2.19 -- print the markdown tables that go into reports/phase2/family_randomwalk.md."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPORTS = Path("../reports/phase2")
TIDY = REPORTS / "family_randomwalk.csv"
TESTS = Path("data_R1/rwalk/family_randomwalk_tests.csv")
FAMS = ["margin_lorentz", "margin_euclid", "rwalk", "transe_kg"]
DIMS = [32, 64, 128, 256]


def seed_cell(g: pd.DataFrame) -> str:
    """mean over seeds [min, max] -- with 3 seeds the range is more honest than a CI."""
    v = g["mean"].to_numpy(float)
    if v.size == 0:
        return "--"
    return f"{v.mean():.3f} [{v.min():.3f}, {v.max():.3f}]"


def curve_table(df, metric, layer):
    print(f"\n### {metric}  layer={layer}   (mean of seeds [min, max])\n")
    print("| dataset | protocol | family | d=32 | d=64 | d=128 | d=256 |")
    print("|---|---|---|---|---|---|---|")
    for ds in ["hpo", "do"]:
        for proto in ["full", "inductive"]:
            base = df[(df.family == "text_baseline") & (df.dataset == ds) &
                      (df.protocol == proto) & (df.layer == layer) & (df.metric == metric)]
            for fam in FAMS:
                cells = []
                for d in DIMS:
                    g = df[(df.family == fam) & (df.dataset == ds) & (df.protocol == proto) &
                           (df.dim == d) & (df.layer == layer) & (df.metric == metric)]
                    cells.append(seed_cell(g))
                print(f"| {ds} | {proto} | {fam} | " + " | ".join(cells) + " |")
            if not base.empty:
                print(f"| {ds} | {proto} | *text_baseline* | " +
                      " | ".join([seed_cell(base)] * 4) + " |")


def contrast_table(t, A, B, metric, layer):
    sub = t[(t.A == A) & (t.B == B) & (t.metric == metric) & (t.layer == layer)]
    if sub.empty:
        return
    print(f"\n### {A} - {B}   {metric}  layer={layer}\n")
    print("| dataset | protocol | d | n | A | B | diff [95% CI] (per-seed range) | "
          "sign consistent | min p_Holm |")
    print("|---|---|---|---|---|---|---|---|---|")
    for (ds, proto, d), g in sub.groupby(["dataset", "protocol", "dim"]):
        dm = g["diff_mean"].to_numpy()
        lo = g["diff_lo"].to_numpy(); hi = g["diff_hi"].to_numpy()
        print(f"| {ds} | {proto} | {d} | {int(g['n'].mean())} | {g['A_mean'].mean():.3f} | "
              f"{g['B_mean'].mean():.3f} | {dm.mean():+.3f} [{lo.mean():+.3f}, {hi.mean():+.3f}] "
              f"({dm.min():+.3f}..{dm.max():+.3f}) | "
              f"{bool(g['sign_consistent_across_seeds'].iloc[0])} | {g['p_holm'].max():.3g} |")


def main() -> None:
    df = pd.read_csv(TIDY)
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "curve"):
        for layer in ["all", "L-sub", "L-part", "L-zero"]:
            curve_table(df, "hyem_no_gate/QH_parent_hits10", layer)
        curve_table(df, "hyem_no_gate/QH_parent_mrr", "all")
        curve_table(df, "hyem_no_gate/QH_parent_mrr", "L-zero")
        curve_table(df, "hyem_soft/QH_parent_hits10", "all")
    if what in ("all", "tests") and TESTS.exists():
        t = pd.read_csv(TESTS)
        for A, B in [("rwalk", "margin_euclid"), ("rwalk", "margin_lorentz"),
                     ("rwalk", "transe_kg"), ("margin_euclid", "transe_kg")]:
            for layer in ["all", "L-zero"]:
                contrast_table(t, A, B, "hyem_no_gate/QH_parent_hits10", layer)
    if what in ("all", "raw"):
        r = df[df.family == "rwalk_raw"]
        if not r.empty:
            print("\n### rwalk_raw (no L2 normalisation) vs rwalk, "
                  "QH_parent_hits10 layer=all, protocol=full, seed 0\n")
            print("| dataset | d | rwalk (undirected, L2-normalised) | rwalk_raw (no norm.) | "
                  "rwalk_directed (parent->child walks) |")
            print("|---|---|---|---|---|")
            for ds in ["hpo", "do"]:
                for d in DIMS:
                    sel = lambda f: df[(df.family == f) & (df.dataset == ds) &
                                       (df.protocol == "full") & (df.dim == d) &
                                       (df.seed == 0) & (df.layer == "all") &
                                       (df.metric == "hyem_no_gate/QH_parent_hits10")]["mean"]
                    a, b, c = sel("rwalk"), sel("rwalk_raw"), sel("rwalk_directed")
                    if b.empty:
                        continue
                    cc = f"{c.iloc[0]:.3f}" if not c.empty else "--"
                    print(f"| {ds} | {d} | {a.iloc[0]:.3f} | {b.iloc[0]:.3f} | {cc} |")
    if what in ("all", "qe"):
        print("\n### Q-E guard rail (hyem_soft QE Hits@1, mean of seeds)\n")
        q = df[(df.metric == "hyem_soft/QE_hits1") & (df.layer == "all")]
        print(q.groupby(["dataset", "protocol", "family", "dim"])["mean"].mean()
              .unstack("dim").to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
