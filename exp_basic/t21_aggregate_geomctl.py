#!/usr/bin/env python
"""Aggregate the T2.1 geometry-control runs into the two tidy CSVs.

Reads every data_R1/geomctl/<geometry>_<dataset>_dim<D>/ directory produced by
run_geomctl_R1.sh and emits:

  data_R1/geomctl/geometry_control.csv
      geometry, dim, dataset, layer, metric, n, mean, lo, hi, params,
      params_per_edge
  data_R1/geomctl/geometry_control_tests.csv
      paired hyperbolic-vs-euclidean-twin tests (bootstrap CI of the paired
      difference + Wilcoxon signed-rank + Holm)

`params` is the number of FREE STRUCTURAL parameters, i.e. the node coordinate
table N x d -- the quantity the memorization question is about. The adapter
(768 x d + d) is reported separately in the report, not folded in here, because
it is shared by both geometries and does not grow with the graph.

The text baseline (`euclid_text`) has no structural embedding at all; it is
emitted once per dataset with geometry="text_baseline", dim=0, params=0, and is
taken from the lorentz d=32 cell, which is bit-for-bit identical to the frozen
R0 artifacts.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hyem.eval.stats import bootstrap_ci, holm_correction, paired_bootstrap_diff, wilcoxon_signed_rank
from hyem.eval.stratify import load_run, stratify_queries
from hyem.io import read_jsonl

ROOT = Path("data_R1/geomctl")
SUB = "5000_seed0"
NAME_RE = re.compile(r"^(lorentz|euclidean)_(hpo|do)_dim(\d+)$")
DIMS = [32, 64, 128, 256]
LAYERS = ["all", "L-sub", "L-part", "L-zero"]
# hyem_no_gate is the PURE structural branch -- the object the geometry control
# is about. hyem_soft is the routed system whose Q-H number proposition P
# quotes (0.234 -> 0.750), so it is carried along as the system-level readout.
METHODS = ["hyem_no_gate", "hyem_soft"]


def qh_metric_values(df: pd.DataFrame, layer_of: dict, layer: str, metric: str) -> np.ndarray:
    qh = df[df["type"] == "QH"].copy()
    qh["layer"] = qh["qid"].map(layer_of)
    if layer != "all":
        qh = qh[qh["layer"] == layer]
    qh = qh.sort_values("qid")
    return qh[metric].values, qh["qid"].values


def qe_metric_values(df: pd.DataFrame, metric: str):
    qe = df[df["type"] == "QE"].sort_values("qid")
    return qe[metric].values, qe["qid"].values


def main() -> None:
    cells = {}
    for p in sorted(ROOT.iterdir()):
        m = NAME_RE.match(p.name) if p.is_dir() else None
        if not m:
            continue
        geom, ds, dim = m.group(1), m.group(2), int(m.group(3))
        cells[(geom, ds, dim)] = p / ds / SUB

    datasets = sorted({k[1] for k in cells})
    strata, graph_size = {}, {}
    for ds in datasets:
        run = cells[("lorentz", ds, 32)]
        meta = load_run(run)
        queries = read_jsonl(run / "queries_test.jsonl")
        qids = [l.strip() for l in open(run / "query_ids_test.txt", encoding="utf-8") if l.strip()]
        for q, qid in zip(queries, qids):
            q["qid"] = qid
        strata[ds] = {qid: s.layer for qid, s in stratify_queries(queries, meta["id2name"], "QH").items()}
        n_nodes = sum(1 for _ in open(run / "node_ids.txt", encoding="utf-8"))
        n_edges = len(pd.read_csv(run / "edges.csv"))
        graph_size[ds] = (n_nodes, n_edges)
        print(f"[{ds}] {n_nodes} nodes / {n_edges} is-a edges; "
              f"strata: " + ", ".join(f"{lay}={sum(v == lay for v in strata[ds].values())}"
                                      for lay in LAYERS[1:]))

    # ---- cache every per-query frame ---------------------------------------
    per_query = {}
    for (geom, ds, dim), run in cells.items():
        for method in METHODS + ["euclid_text"]:
            per_query[(geom, ds, dim, method)] = pd.read_csv(
                run / "results" / f"per_query_{method}.csv")

    # ---- (metric key, per-query column, query type) -------------------------
    QH_METRICS = [("QH_parent_hits10", "hits10"), ("QH_parent_mrr", "rr")]
    QE_METRICS = [("QE_hits1", "hits1"), ("QE_hits10", "hits10"), ("QE_mrr", "rr")]

    rows = []

    def emit(geom, dim, ds, layer, metric, vals, params):
        e = bootstrap_ci(vals)
        n_edges = graph_size[ds][1]
        rows.append({"geometry": geom, "dim": dim, "dataset": ds, "layer": layer,
                     "metric": metric, "n": e.n, "mean": e.mean, "lo": e.lo, "hi": e.hi,
                     "params": params,
                     "params_per_edge": round(params / n_edges, 4) if n_edges else np.nan})

    for (geom, ds, dim), run in sorted(cells.items()):
        n_nodes, _ = graph_size[ds]
        params = n_nodes * dim
        for method in METHODS:
            df = per_query[(geom, ds, dim, method)]
            for mkey, col in QH_METRICS:
                for layer in LAYERS:
                    vals, _ = qh_metric_values(df, strata[ds], layer, col)
                    emit(geom, dim, ds, layer, f"{method}/{mkey}", vals, params)
            for mkey, col in QE_METRICS:
                vals, _ = qe_metric_values(df, col)
                emit(geom, dim, ds, "all", f"{method}/{mkey}", vals, params)

    # ---- text baseline (no structural parameters) ---------------------------
    for ds in datasets:
        df = per_query[("lorentz", ds, 32, "euclid_text")]
        for mkey, col in QH_METRICS:
            for layer in LAYERS:
                vals, _ = qh_metric_values(df, strata[ds], layer, col)
                emit("text_baseline", 0, ds, layer, f"euclid_text/{mkey}", vals, 0)
        for mkey, col in QE_METRICS:
            vals, _ = qe_metric_values(df, col)
            emit("text_baseline", 0, ds, "all", f"euclid_text/{mkey}", vals, 0)

    out = pd.DataFrame(rows).sort_values(["metric", "dataset", "layer", "geometry", "dim"])
    out.to_csv(ROOT / "geometry_control.csv", index=False)
    print(f"wrote {len(out)} rows -> {ROOT/'geometry_control.csv'}")

    # ---- paired tests: lorentz vs euclidean twin ----------------------------
    trows = []
    for ds in datasets:
        for dim in DIMS:
            for method in METHODS:
                dh = per_query[("lorentz", ds, dim, method)]
                de = per_query[("euclidean", ds, dim, method)]
                for mkey, col in QH_METRICS:
                    for layer in LAYERS:
                        a, qa = qh_metric_values(dh, strata[ds], layer, col)
                        b, qb = qh_metric_values(de, strata[ds], layer, col)
                        assert list(qa) == list(qb), "paired queries must align"
                        trows.append(_test_row(ds, dim, layer, f"{method}/{mkey}", a, b))
                for mkey, col in QE_METRICS:
                    a, qa = qe_metric_values(dh, col)
                    b, qb = qe_metric_values(de, col)
                    assert list(qa) == list(qb), "paired queries must align"
                    trows.append(_test_row(ds, dim, "all", f"{method}/{mkey}", a, b))

    tests = pd.DataFrame(trows)
    # Holm family = one metric (e.g. hyem_no_gate/QH_parent_hits10) across the
    # 2 datasets x 4 dims x 4 layers it is measured on. Stated explicitly so the
    # correction can be reproduced; a single global family over all 8 metrics
    # would mix the primary claim with the Q-E guard rails.
    tests["holm_family"] = tests["metric"]
    tests["p_holm"] = np.nan
    tests["reject_holm"] = False
    tests["holm_n_tests"] = 0
    for fam, sub in tests.groupby("holm_family"):
        h = holm_correction(sub["p_value"].values)
        tests.loc[sub.index, "p_holm"] = h["p_adjusted"]
        tests.loc[sub.index, "reject_holm"] = h["reject"]
        tests.loc[sub.index, "holm_n_tests"] = h["n_tests"]
    tests = tests.sort_values(["metric", "dataset", "layer", "dim"])
    tests.to_csv(ROOT / "geometry_control_tests.csv", index=False)
    print(f"wrote {len(tests)} rows -> {ROOT/'geometry_control_tests.csv'}")


def _test_row(ds: str, dim: int, layer: str, metric: str, a: np.ndarray, b: np.ndarray) -> dict:
    """One paired hyperbolic(a) vs euclidean-twin(b) comparison."""
    ea, eb = bootstrap_ci(a), bootstrap_ci(b)
    diff = paired_bootstrap_diff(a, b)
    stat, p, nnz = wilcoxon_signed_rank(a, b)
    return {"dataset": ds, "dim": dim, "layer": layer, "metric": metric, "n": ea.n,
            "hyp_mean": ea.mean, "hyp_lo": ea.lo, "hyp_hi": ea.hi,
            "euc_mean": eb.mean, "euc_lo": eb.lo, "euc_hi": eb.hi,
            "diff_mean": diff.mean, "diff_lo": diff.lo, "diff_hi": diff.hi,
            "wilcoxon_stat": stat, "p_value": p, "n_nonzero": nnz}


if __name__ == "__main__":
    main()
