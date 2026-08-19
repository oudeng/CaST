#!/usr/bin/env python
"""Aggregate the T1.7 capacity-probe runs into the two tidy CSVs.

Reads every data_R1/probe/<config>/ directory produced by run_probe_R1.sh and
emits:

  data_R1/probe/capacity_probe.csv     probe, config, dataset, layer, metric,
                                       n, mean, lo, hi, train_seconds
  data_R1/probe/radius_budget_check.csv  ||log0(x_v)|| distribution per config

Metrics are named "<method>/<metric>" so the mandated column set is kept while
still distinguishing the pure hyperbolic branch (hyem_no_gate) from the routed
system (hyem_hard / hyem_soft).

The baseline config (dim=32, linear, lambda_text=0) is emitted once per probe
axis so each axis is self-contained and directly plottable.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hyem.eval.stats import bootstrap_ci
from hyem.eval.stratify import load_run, stratify_queries
from hyem.io import read_jsonl

PROBE_ROOT = Path("data_R1/probe")
SUB = "5000_seed0"
METHODS = ["hyem_no_gate", "hyem_hard", "hyem_soft"]
BASELINE = (32, "linear", 0.0)
NAME_RE = re.compile(r"^(hpo|do)_dim(\d+)_(linear|mlp2|mlp3)_lt([0-9.]+)$")


def probe_axes(dim: int, adapter: str, lam: float) -> list[str]:
    """Which probe axis (or axes) this configuration belongs to."""
    d, a, l = BASELINE
    if (dim, adapter, lam) == BASELINE:
        return ["dim", "adapter", "lambda_text"]      # shared anchor
    varied = [n for n, v, b in
              (("dim", dim, d), ("adapter", adapter, a), ("lambda_text", lam, l)) if v != b]
    return varied if len(varied) == 1 else ["combined"]


def main() -> None:
    cfg_dirs = sorted(p for p in PROBE_ROOT.iterdir() if p.is_dir() and NAME_RE.match(p.name))
    rows, rad_rows = [], []
    strata_cache: dict[str, dict] = {}

    for cdir in cfg_dirs:
        ds, dim, adapter, lam = NAME_RE.match(cdir.name).groups()
        dim, lam = int(dim), float(lam)
        run = cdir / ds / SUB
        timing = json.loads((cdir / "timing.json").read_text())
        train_s = timing["train_seconds"]
        cfg_label = f"dim={dim},adapter={adapter},lambda_text={lam}"

        # ---- radius budget -------------------------------------------------
        rs = json.loads((run / "radius_stats.json").read_text())["u_hyem"]
        rad_rows.append({
            "config": cfg_label, "dataset": ds, "dim": dim, "adapter": adapter,
            "lambda_text": lam, "n_nodes": rs["n"], "radius_budget": rs["radius_budget"],
            "min": rs["min"], "mean": rs["mean"], "p50": rs["p50"], "p95": rs["p95"],
            "p99": rs["p99"], "max": rs["max"],
            "n_exceed": rs["n_exceed"], "frac_exceed": rs["frac_exceed"],
        })

        # ---- lexical strata (identical across configs of a dataset) ---------
        if ds not in strata_cache:
            meta = load_run(run)
            queries = read_jsonl(run / "queries_test.jsonl")
            qids = [l.strip() for l in open(run / "query_ids_test.txt", encoding="utf-8") if l.strip()]
            for q, qid in zip(queries, qids):
                q["qid"] = qid
            st = stratify_queries(queries, meta["id2name"], "QH")
            strata_cache[ds] = {qid: s.layer for qid, s in st.items()}
        layer_of = strata_cache[ds]

        for method in METHODS:
            df = pd.read_csv(run / "results" / f"per_query_{method}.csv")
            qh = df[df["type"] == "QH"].copy()
            qh["layer"] = qh["qid"].map(layer_of)
            qe = df[df["type"] == "QE"]

            groups = [("all", qh["hits10"].values)]
            for lay in ["L-sub", "L-part", "L-zero"]:
                groups.append((lay, qh.loc[qh["layer"] == lay, "hits10"].values))

            for probe in probe_axes(dim, adapter, lam):
                for lay, vals in groups:
                    e = bootstrap_ci(vals)
                    rows.append({"probe": probe, "config": cfg_label, "dataset": ds,
                                 "layer": lay, "metric": f"{method}/QH_parent_hits10",
                                 "n": e.n, "mean": e.mean, "lo": e.lo, "hi": e.hi,
                                 "train_seconds": train_s})
                e = bootstrap_ci(qe["hits10"].values)
                rows.append({"probe": probe, "config": cfg_label, "dataset": ds,
                             "layer": "all", "metric": f"{method}/QE_hits10",
                             "n": e.n, "mean": e.mean, "lo": e.lo, "hi": e.hi,
                             "train_seconds": train_s})

    out = pd.DataFrame(rows)
    out.to_csv(PROBE_ROOT / "capacity_probe.csv", index=False)
    pd.DataFrame(rad_rows).sort_values(["dataset", "lambda_text", "dim", "adapter"]).to_csv(
        PROBE_ROOT / "radius_budget_check.csv", index=False)
    print(f"wrote {len(out)} rows -> {PROBE_ROOT/'capacity_probe.csv'}")
    print(f"wrote {len(rad_rows)} rows -> {PROBE_ROOT/'radius_budget_check.csv'}")


if __name__ == "__main__":
    main()
