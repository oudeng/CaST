#!/usr/bin/env python
"""T10.2 follow-up -- one weight-selection regime for every row of Table III.

Phase 9's main table took CaST-4 from T8.28 (one weight vector per protocol,
frozen across ontologies and seeds) but CaST-2, CaST-3 and BM25+dense from
T8.16, whose `frozen` mode uses ONE vector for every ontology *and* protocol.
Global freezing costs CaST-4 up to 0.052 and CaST-3 only 0.014, so the mixed
table flattered the four-signal system, and the caption said "one vector per
protocol" of rows for which that was not true.

t828 was re-run with `--systems cast4_max cast3 cast2 bm25_dense` once per
protocol, which puts every weighted system through the identical selection.
This assembles those three runs into one report and recomputes every contrast
the paper quotes, paired per seed with Holm over the five seeds.

Writes reports/phase8/perprotocol_baselines.csv (levels + contrasts) and
reports/phase10/perprotocol_contrasts.csv (the contrasts the text quotes).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t251_common import REPO
from t251_routing import bb_diff, block_bootstrap

from hyem.eval.stats import holm_correction, wilcoxon_signed_rank

P8 = Path("CAST_ROOT/reports/phase8")
P10 = Path("CAST_ROOT/reports/phase10")
DUMP = REPO / "data_R1" / "p8_channel"
PROTOCOLS = ["inductive", "edge_holdout", "full"]
DS = ["hpo", "do", "go"]
PAIRS = [("cast4_max", "cast3"), ("cast4_max", "bm25_dense"),
         ("cast4_max", "cast2"), ("cast3", "bm25_dense"), ("cast2", "bm25_dense")]


def contrast(g, a, b, n_boot=10000):
    per, pv = [], []
    for _, gg in g.groupby("seed"):
        va, vb = gg[a].values, gg[b].values
        _, p, _ = wilcoxon_signed_rank(va, vb)
        per.append(float((va - vb).mean()))
        pv.append(p)
    h = holm_correction(np.array(pv))
    bb = block_bootstrap({a: g[a].values, b: g[b].values}, n_boot=n_boot)
    m, lo, hi = bb_diff(bb, a, b)
    return {"value": m, "lo": lo, "hi": hi, "mean_over_cells": float(np.mean(per)),
            "n_positive": int((np.array(per) > 0).sum()),
            "n_cells_holm_reject": int(h["reject"].sum()), "n_seeds": len(per),
            "per_seed": ";".join(f"{x:+.4f}" for x in per)}


def weights():
    """The vector each system settled on, per protocol, from the run's own log.

    t828 prints the selected simplex point but did not persist it; parsing its
    stdout keeps the paper's weight table generated rather than typed.
    """
    rows = []
    for proto in PROTOCOLS:
        log = P10 / f"ppb_{proto}.log"
        if not log.exists():
            continue
        for line in log.read_text(encoding="utf-8").splitlines():
            if not line.startswith("[weight]"):
                continue
            parts = line.split()
            r = {"protocol": proto, "system": parts[1]}
            for kv in parts[4:]:
                k, v = kv.split("=")
                r[k] = float(v)
            rows.append(r)
    df = pd.DataFrame(rows).fillna(0.0)
    df.to_csv(P10 / "perprotocol_weights.csv", index=False)
    print(f"[write] perprotocol_weights.csv ({len(df)})")
    return df


def rrf_vs_published():
    """RRF against the constants the paper ships, not against the global vector.

    T8.19 contrasted RRF with the globally frozen CaST-4 because that is what it
    had per-query dumps for. The published system uses per-protocol constants, so
    the deployment claim needs this comparison too; it is a difference of two
    five-seed means with their own bootstrap intervals, not a paired test.
    """
    fb = pd.read_csv(P8 / "fusion_baselines.csv")
    r = fb[(fb.section == "level") & (fb.layer == "ALL")
           & (fb.protocol == "inductive") & (fb.system == "rrf_equal")]
    pp = pd.read_csv(P8 / "traverse_channel_design.csv")
    pp = pp[(pp.section == "level") & (pp.layer == "ALL")
            & (pp.protocol == "inductive") & (pp.system == "cast4_max")]
    rows = []
    for d in DS:
        a, b = r[r.dataset == d], pp[pp.dataset == d]
        rows.append({"dataset": d, "protocol": "inductive",
                     "rrf_equal": round(float(a.value.iloc[0]), 4),
                     "cast4_perprotocol": round(float(b.value.iloc[0]), 4),
                     "value": round(float(a.value.iloc[0]) - float(b.value.iloc[0]), 4),
                     "rrf_lo": float(a.lo.iloc[0]), "rrf_hi": float(a.hi.iloc[0])})
    df = pd.DataFrame(rows)
    df.to_csv(P10 / "rrf_vs_published.csv", index=False)
    print(f"[write] rrf_vs_published.csv ({len(df)})")
    return df


def main():
    P10.mkdir(parents=True, exist_ok=True)
    wt = weights()
    rrf_vs_published()
    lev = pd.concat([pd.read_csv(P8 / f"traverse_channel_design_ppb_{p}.csv")
                     for p in PROTOCOLS if (P8 / f"traverse_channel_design_ppb_{p}.csv").exists()],
                    ignore_index=True)
    lev.to_csv(P8 / "perprotocol_baselines.csv", index=False)
    print(f"[write] perprotocol_baselines.csv ({len(lev)})")

    pq = pd.concat([pd.read_csv(DUMP / f"channel_perquery_ppb_{p}.csv")
                    for p in PROTOCOLS if (DUMP / f"channel_perquery_ppb_{p}.csv").exists()],
                   ignore_index=True)
    pq = pq[pq.answerable == 1]

    rows = []
    for proto in PROTOCOLS:
        for ds in DS:
            for layer in ("ALL", "L-zero"):
                g = pq[(pq.protocol == proto) & (pq.dataset == ds)]
                if layer != "ALL":
                    g = g[g.layer == layer]
                if g.empty:
                    continue
                for a, b in PAIRS:
                    rows.append({"protocol": proto, "dataset": ds, "layer": layer,
                                 "contrast": f"{a}-{b}", "n": len(g),
                                 "mean_a": float(g[a].mean()), "mean_b": float(g[b].mean()),
                                 **contrast(g, a, b)})
    df = pd.DataFrame(rows)
    df.to_csv(P10 / "perprotocol_contrasts.csv", index=False)
    print(f"[write] perprotocol_contrasts.csv ({len(df)})")

    print("\n=== selected vectors ===")
    print(wt.to_string(index=False))
    print("\n=== levels, ALL stratum, one vector per protocol ===")
    L = lev[(lev.section == "level") & (lev.layer == "ALL")]
    print(L.pivot_table(index=["protocol", "system"], columns="dataset",
                        values="value").round(4).to_string())
    print("\n=== the contrasts the main text quotes (ALL stratum) ===")
    s = df[df.layer == "ALL"]
    for proto in PROTOCOLS:
        for a, b in PAIRS[:2]:
            k = s[(s.protocol == proto) & (s.contrast == f"{a}-{b}")]
            if k.empty:
                continue
            out = " / ".join(f"{k[k.dataset==d].value.iloc[0]:+.4f} "
                             f"({int(k[k.dataset==d].n_positive.iloc[0])}/"
                             f"{int(k[k.dataset==d].n_cells_holm_reject.iloc[0])})"
                             for d in DS)
            print(f"  {proto:12s} {a}-{b:11s} {out}")


if __name__ == "__main__":
    main()
