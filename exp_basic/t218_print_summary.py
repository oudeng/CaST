#!/usr/bin/env python
"""T2.18 -- console tables that the report quotes. Read-only over the CSVs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

R = Path("../reports/phase2")
FS2 = Path("data_R1/fs2")
pd.set_option("display.width", 220)

tidy = pd.read_csv(R / "fullscale_capacity_curve.csv")
agg = pd.read_csv(R / "fullscale_capacity_seedagg.csv")
tests = pd.read_csv(FS2 / "fullscale_capacity_tests.csv")
scale = pd.read_csv(R / "fullscale_capacity_scale.csv")
sysvt = pd.read_csv(R / "fullscale_capacity_system_vs_text.csv")

H10, MRR = "QH_parent_hits10", "QH_parent_mrr"


def pooled(df, fam, ds, sc, proto, dim, layer, metric, method="hyem_no_gate"):
    """Bootstrap CI over the concatenated per-seed query means is not available
    here; report mean over seeds with the seed-level CI from the aggregate."""
    a = agg[(agg.family == fam) & (agg.dataset == ds) & (agg.scale == sc)
            & (agg.protocol == proto) & (agg.dim == dim) & (agg.layer == layer)
            & (agg.metric == metric) & (agg.method == method)
            & (agg.query_set == "all_qh")]
    return a


print("=" * 100)
print("1. FULL-SCALE CAPACITY CURVE -- Q-H Parent Hits@10, structural branch, layer ALL")
print("   (mean over 3 seeds [seed-level bootstrap CI]; per-seed query-level CIs in the tidy CSV)")
print("=" * 100)
for ds in ("hpo", "do"):
    for proto in ("full", "inductive"):
        print(f"\n-- {ds.upper()}-full / {proto} --")
        for fam in ("margin_lorentz", "margin_euclid", "rwalk", "transe_kg"):
            cells = []
            for d in (32, 64, 128, 256):
                a = pooled(tidy, fam, ds, "full", proto, d, "all", H10)
                a = agg[(agg.family == fam) & (agg.dataset == ds) & (agg.scale == "full")
                        & (agg.protocol == proto) & (agg.dim == d) & (agg.layer == "all")
                        & (agg.metric == H10) & (agg.method == "hyem_no_gate")
                        & (agg.query_set == "all_qh")]
                cells.append("  --  " if a.empty else
                             f"{a['mean'].iloc[0]:.3f}[{a['ci_lo'].iloc[0]:.3f},{a['ci_hi'].iloc[0]:.3f}]")
            print(f"   {fam:16s} " + " ".join(f"{c:>22s}" for c in cells))
        t = agg[(agg.family == "text_baseline") & (agg.dataset == ds) & (agg.scale == "full")
                & (agg.protocol == proto) & (agg.layer == "all") & (agg.metric == H10)
                & (agg.query_set == "all_qh") & (agg.method == "hyem_no_gate")]
        if not t.empty:
            print(f"   {'text_baseline':16s} {t['mean'].iloc[0]:.3f} "
                  f"[{t['ci_lo'].iloc[0]:.3f},{t['ci_hi'].iloc[0]:.3f}]  (d-independent)")

print("\n" + "=" * 100)
print("1b. same, Q-H Parent MRR")
print("=" * 100)
for ds in ("hpo", "do"):
    for proto in ("full", "inductive"):
        print(f"\n-- {ds.upper()}-full / {proto} --")
        for fam in ("margin_lorentz", "margin_euclid", "rwalk", "transe_kg", "text_baseline"):
            cells = []
            for d in ((0,) if fam == "text_baseline" else (32, 64, 128, 256)):
                a = agg[(agg.family == fam) & (agg.dataset == ds) & (agg.scale == "full")
                        & (agg.protocol == proto) & (agg.dim == d) & (agg.layer == "all")
                        & (agg.metric == MRR) & (agg.method == "hyem_no_gate")
                        & (agg.query_set == "all_qh")]
                cells.append("  --  " if a.empty else f"{a['mean'].iloc[0]:.3f}")
            print(f"   {fam:16s} " + " ".join(f"{c:>8s}" for c in cells))

print("\n" + "=" * 100)
print("2. WHERE DOES THE lorentz - euclidean-twin SIGN FLIP? (Hits@10, ALL, all_qh)")
print("   per-seed paired difference; 'pos' = seeds favouring hyperbolic")
print("=" * 100)
cx = tests[(tests.A == "margin_lorentz") & (tests.B == "margin_euclid")
           & (tests.layer == "all") & (tests.query_set == "all_qh")
           & (tests.metric == H10) & (tests.scale == "full")]
for ds in ("hpo", "do"):
    for proto in ("full", "inductive"):
        print(f"\n-- {ds.upper()}-full / {proto} --")
        print(f"   {'d':>4s} {'mean diff':>10s} {'per-seed':>34s} {'sign?':>6s} "
              f"{'min p_holm':>11s}")
        for d in (32, 64, 128, 256):
            g = cx[(cx.dataset == ds) & (cx.protocol == proto) & (cx.dim == d)]
            if g.empty:
                continue
            per = " ".join(f"{v:+.4f}[{lo:+.4f},{hi:+.4f}]"[:11]
                           for v, lo, hi in zip(g.diff_mean, g.diff_lo, g.diff_hi))
            sc = "yes" if bool(g.sign_consistent_across_seeds.iloc[0]) else "NO"
            print(f"   {d:>4d} {g.diff_mean.mean():+10.4f} {per:>34s} {sc:>6s} "
                  f"{g.p_holm.min():11.2e}   (rejects: {int(g.reject_holm.sum())}/3)")

print("\n" + "=" * 100)
print("3. DOES DEEPWALK COLLAPSE AT FULL SCALE? 5k -> full, structural branch, ALL")
print("=" * 100)
s = scale[(scale.layer == "all") & (scale.metric == H10)]
for ds in ("hpo", "do"):
    for proto in ("full", "inductive"):
        print(f"\n-- {ds.upper()} / {proto} --   (5k -> full  [delta], ratio)")
        for fam in ("margin_lorentz", "margin_euclid", "rwalk", "transe_kg", "text_baseline"):
            row = []
            for d in ((0,) if fam == "text_baseline" else (32, 64, 128, 256)):
                g = s[(s.family == fam) & (s.dataset == ds) & (s.protocol == proto)
                      & (s.dim == d)]
                if g.empty:
                    row.append("      --      ")
                    continue
                g = g.iloc[0]
                row.append(f"{g.mean_5k:.3f}->{g.mean_full:.3f} "
                           f"[{g.delta:+.3f}] x{g.ratio:.2f}"
                           + ("" if g.sign_consistent else "*"))
            print(f"   {fam:16s} " + "  ".join(row))

print("\n" + "=" * 100)
print("4a. rwalk MINUS margin_lorentz at FULL scale (paired, per seed), Hits@10 ALL")
print("=" * 100)
rw = tests[(tests.A == "rwalk") & (tests.B == "margin_lorentz") & (tests.layer == "all")
           & (tests.query_set == "all_qh") & (tests.metric == H10) & (tests.scale == "full")]
for ds in ("hpo", "do"):
    for proto in ("full", "inductive"):
        print(f"\n-- {ds.upper()}-full / {proto} --")
        for d in (32, 64, 128, 256):
            g = rw[(rw.dataset == ds) & (rw.protocol == proto) & (rw.dim == d)]
            if g.empty:
                continue
            per = "  ".join(f"{v:+.4f}" for v in g.diff_mean)
            print(f"   d={d:<4d} mean {g.diff_mean.mean():+.4f}   per-seed {per}   "
                  f"sign_consistent={bool(g.sign_consistent_across_seeds.iloc[0])}  "
                  f"Holm rejects {int(g.reject_holm.sum())}/3  min p_holm {g.p_holm.min():.1e}")

print("\n" + "=" * 100)
print("4b. rwalk MINUS text_baseline at FULL scale, Hits@10 ALL (is any family above text?)")
print("=" * 100)
rt = tests[(tests.A == "rwalk") & (tests.B == "text_baseline") & (tests.layer == "all")
           & (tests.query_set == "all_qh") & (tests.metric == H10) & (tests.scale == "full")]
ml = tests[(tests.A == "margin_lorentz") & (tests.B == "text_baseline") & (tests.layer == "all")
           & (tests.query_set == "all_qh") & (tests.metric == H10) & (tests.scale == "full")]
for ds in ("hpo", "do"):
    for proto in ("full", "inductive"):
        for name, tt in (("rwalk", rt), ("margin_lorentz", ml)):
            g = tt[(tt.dataset == ds) & (tt.protocol == proto) & (tt.dim == 256)]
            if g.empty:
                continue
            print(f"   {ds.upper()}-full/{proto:9s} d=256 {name:15s} "
                  f"{g.diff_mean.mean():+.4f}  per-seed "
                  + " ".join(f"{v:+.4f}" for v in g.diff_mean)
                  + f"  Holm rejects {int(g.reject_holm.sum())}/3")

print("\n" + "=" * 100)
print("5. PER-STRATUM: structural branch at FULL scale, d=256, Hits@10")
print("=" * 100)
for ds in ("hpo", "do"):
    for proto in ("full", "inductive"):
        print(f"\n-- {ds.upper()}-full / {proto} / d=256 --")
        print(f"   {'family':16s} " + " ".join(f"{L:>18s}" for L in
                                               ("all", "L-sub", "L-part", "L-zero")))
        for fam in ("margin_lorentz", "margin_euclid", "rwalk", "transe_kg", "text_baseline"):
            d = 0 if fam == "text_baseline" else 256
            cells = []
            for L in ("all", "L-sub", "L-part", "L-zero"):
                a = agg[(agg.family == fam) & (agg.dataset == ds) & (agg.scale == "full")
                        & (agg.protocol == proto) & (agg.dim == d) & (agg.layer == L)
                        & (agg.metric == H10) & (agg.method == "hyem_no_gate")
                        & (agg.query_set == "all_qh")]
                cells.append("   --  " if a.empty else
                             f"{a['mean'].iloc[0]:.3f} (n={a['n_queries_mean'].iloc[0]:.0f})")
            print(f"   {fam:16s} " + " ".join(f"{c:>18s}" for c in cells))

print("\n" + "=" * 100)
print("6. ROUTED SYSTEM (hyem_soft) MINUS text index, per stratum -- the T2.15 table,")
print("   recomputed for every family. FULL scale, inductive, d=256, Hits@10.")
print("=" * 100)
sv = sysvt[(sysvt.scale == "full") & (sysvt.protocol == "inductive") & (sysvt.dim == 256)
           & (sysvt.metric == H10) & (sysvt.query_set == "all_qh")]
for ds in ("hpo", "do"):
    print(f"\n-- {ds.upper()}-full --")
    print(f"   {'family':16s} " + " ".join(f"{L:>26s}" for L in
                                           ("all", "L-sub", "L-part", "L-zero")))
    for fam in ("margin_lorentz", "margin_euclid", "rwalk"):
        cells = []
        for L in ("all", "L-sub", "L-part", "L-zero"):
            g = sv[(sv.family == fam) & (sv.dataset == ds) & (sv.layer == L)]
            if g.empty:
                cells.append("      --      ")
                continue
            m = g.diff_mean.mean()
            rej = int(g.reject_holm.sum())
            cells.append(f"{m:+.3f} (n={g.n.mean():.0f}, {rej}/3 sig)")
        print(f"   {fam:16s} " + " ".join(f"{c:>26s}" for c in cells))

print("\n" + "=" * 100)
print("7. inductive_eval sensitivity (answerable Q-H only), d=256, Hits@10, ALL")
print("=" * 100)
for ds in ("hpo", "do"):
    for fam in ("margin_lorentz", "margin_euclid", "rwalk", "transe_kg"):
        row = []
        for qs in ("all_qh", "inductive_eval"):
            a = agg[(agg.family == fam) & (agg.dataset == ds) & (agg.scale == "full")
                    & (agg.protocol == "inductive") & (agg.dim == 256) & (agg.layer == "all")
                    & (agg.metric == H10) & (agg.method == "hyem_no_gate")
                    & (agg.query_set == qs)]
            row.append("  --  " if a.empty else
                       f"{qs}={a['mean'].iloc[0]:.3f} (n={a['n_queries_mean'].iloc[0]:.0f})")
        print(f"   {ds.upper():4s} {fam:16s} " + "   ".join(row))
