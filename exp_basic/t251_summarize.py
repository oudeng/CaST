#!/usr/bin/env python
"""T2.5.1 -- print the tables the report and the verdict need.

Pure reader over reports/phase2_5/routing_stratum.csv + routing_decomposition.csv
+ data_R1/routing/disc/disc_metrics.csv. Writes nothing.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("CAST_ROOT/reports/phase2_5")
ROUT = Path("CAST_ROOT/code_HyEm/data_R1/routing")
PRIMARY = "QH_parent_hits10"


def fmt(m, lo, hi):
    return f"{m:.4f} [{lo:.4f}, {hi:.4f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="inductive")
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--qset", default="inductive_eval")
    ap.add_argument("--metric", default=PRIMARY)
    a = ap.parse_args()
    pd.set_option("display.width", 220)

    df = pd.read_csv(OUT / "routing_stratum.csv")
    sel = (df.protocol == a.protocol) & (df.dim == a.dim) & (df.query_set == a.qset) \
          & (df.metric == a.metric) & (df.seed == "pooled") & (df.layer == "all")

    print(f"\n########## SYSTEM MEANS  ({a.metric}, {a.protocol}, d={a.dim}, {a.qset}, pooled) ##########")
    s = df[sel & (df.section == "system")]
    for ds in ("hpo", "do", "go"):
        g = s[s.dataset == ds]
        if g.empty:
            continue
        print(f"\n-- {ds.upper()}  n={int(g['n'].iloc[0])}")
        for _, r in g.iterrows():
            print(f"   {r['system']:22s} {fmt(r['mean'], r['lo'], r['hi'])}")

    print(f"\n########## CONTRASTS vs euclid_text (paired, Holm within family) ##########")
    c = df[sel & (df.section == "contrast")]
    for ds in ("hpo", "do", "go"):
        g = c[c.dataset == ds]
        if g.empty:
            continue
        print(f"\n-- {ds.upper()}")
        for _, r in g.iterrows():
            star = "REJECT" if r["reject_holm"] else "      "
            print(f"   {r['system']:34s} {r['diff_mean']:+.4f} "
                  f"[{r['diff_lo']:+.4f}, {r['diff_hi']:+.4f}]  p_holm={r['p_holm']:.3g} {star}")

    print(f"\n########## PER-SEED CONTRASTS (sign consistency) ##########")
    ps = df[(df.section == "contrast") & (df.protocol == a.protocol) & (df.dim == a.dim)
            & (df.query_set == a.qset) & (df.metric == a.metric) & (df.layer == "all")
            & (df.seed != "pooled")]
    for ds in ("hpo", "do", "go"):
        for sysn in sorted(ps["system"].unique()):
            g = ps[(ps.dataset == ds) & (ps.system == sysn)]
            if g.empty:
                continue
            d = g["diff_mean"].values
            rej = int(g["reject_holm"].sum())
            print(f"   {ds:4s} {sysn:34s} " + ";".join(f"{v:+.4f}" for v in d)
                  + f"   n_pos={(d > 0).sum()}/{len(d)}  holm_reject={rej}/{len(d)}")

    print(f"\n########## STRATIFIED ({a.metric}) ##########")
    for lay in ("L-zero", "L-part", "L-sub"):
        g = df[(df.section == "contrast") & (df.protocol == a.protocol) & (df.dim == a.dim)
               & (df.query_set == a.qset) & (df.metric == a.metric) & (df.layer == lay)
               & (df.seed == "pooled")]
        print(f"\n-- {lay}")
        for _, r in g.iterrows():
            print(f"   {r['dataset']:4s} {r['system']:34s} {r['diff_mean']:+.4f} "
                  f"[{r['diff_lo']:+.4f}, {r['diff_hi']:+.4f}] n={int(r['n'])}")

    dcf = OUT / "routing_decomposition.csv"
    if dcf.exists():
        dc = pd.read_csv(dcf)
        for ref in ("euclid_text", "alpha_const"):
            q = dc[(dc.query_set == a.qset) & (dc.seed == "pooled") & (dc.dim == a.dim)
                   & (dc.protocol == a.protocol) & (dc.reference == ref)]
            print(f"\n########## DECOMPOSITION, reference = {ref} ##########")
            print(q[["dataset", "system", "total", "total_lo", "total_hi", "capture",
                     "leakage", "routed_share", "route_precision", "route_recall",
                     "break_even_precision_matched", "break_even_precision_gate"]]
                  .to_string(index=False))

    dm = ROUT / "disc" / "disc_metrics.csv"
    if dm.exists():
        d = pd.read_csv(dm)
        d = d[(d.split == "test") & (d.protocol == a.protocol)]
        print(f"\n########## DISCRIMINATOR (test split, {a.protocol}) ##########")
        agg = d.groupby(["dataset", "model"]).agg(
            n=("n", "mean"), base=("base_rate", "mean"), acc=("accuracy", "mean"),
            prec=("precision", "mean"), rec=("recall", "mean"), f1=("f1", "mean"),
            auc=("auc", "mean"), auc_sd=("auc", "std")).reset_index()
        print(agg.to_string(index=False))

    sf = OUT / "routing_selection.csv"
    if sf.exists():
        s = pd.read_csv(sf)
        s = s[(s.protocol == a.protocol) & (s.dim == a.dim)]
        print(f"\n########## FROZEN HYPERPARAMETERS (val-selected) ##########")
        print(s[["dataset", "seed", "alpha_c", "tau", "f_lo", "f_hi", "tau_2l",
                 "o_lo", "o_hi", "l_lo", "l_hi", "gamma",
                 "val_routed_share", "val_routed_share_2l"]].to_string(index=False))

    rf = OUT / "routing_reproduction_check.csv"
    if rf.exists():
        r = pd.read_csv(rf)
        print(f"\n########## REPRODUCTION CHECK vs on-disk per-query results ##########")
        print(f"   cells={len(r)}  total pairs={int(r['n'].sum())}  "
              f"mismatches={int(r['n_mismatch'].sum())} "
              f"({100*r['n_mismatch'].sum()/max(1,r['n'].sum()*3):.4f}% of metric cells)")
        bad = r[r.n_mismatch > 0]
        if len(bad):
            print(bad.to_string(index=False))


if __name__ == "__main__":
    main()
