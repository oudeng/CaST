#!/usr/bin/env python
"""Aggregate the T2.13 geometry x protocol matrix.

This fills the one empty cell of Block A. T2.1 varied the geometry but only
under the leaky `full` protocol; T2.2 varied the protocol but only on the
hyperbolic arm. So the surviving headline -- "the full routed system still beats
euclid_text under the strictest protocol" -- had no geometry control.

Outputs (under --out_dir, default ../reports/phase2 -- i.e. HyEm_R1/reports/phase2):

  geometry_control_protocols.csv
      tidy long, one row per
      geometry x protocol x method x dim x dataset x layer x metric x query_set
      with n and a percentile bootstrap 95% CI.

  geometry_control_protocols_tests.csv
      paired tests, Holm-corrected WITHIN each family:

      P_primary     the pre-registered decision family, and nothing else:
                    lorentz - euclidean, protocol=inductive, dim=256,
                    method=hyem_soft, layer=all, metric=QH_parent_hits10,
                    one test per dataset (2 tests). The branch rule G0/G1/G2 is
                    read off THIS family only, so its Holm correction is over 2
                    tests rather than over the whole exploratory grid.
      S_geometry    every other geometry contrast (all protocols, dims,
                    methods, layers). Exploratory; Holm within the family.
      T_vs_text     method - euclid_text inside each geometry arm. This is the
                    twin of the +0.163 / +0.170 reading, and euclid_text is the
                    only arm the edge holdout cannot move (it uses no graph
                    supervision at all), so it also quantifies how much of the
                    inductive protocol's effect is index shrinkage.

Query sets. Under `inductive` a Q-H query whose every gold parent is a
test-split node is unanswerable (that node is not in the index). Those queries
are DROPPED, and every cross-protocol / cross-geometry comparison runs on the
surviving subset ("inductive_eval") so all cells are compared on identical
queries. "all_qh" is reported too, for continuity with Phase 1.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hyem.eval.stats import (bootstrap_ci, holm_correction, paired_bootstrap_diff,
                             wilcoxon_signed_rank)
from hyem.eval.stratify import load_run, stratify_queries
from hyem.io import read_jsonl

GP_RE = re.compile(r"^(lorentz|euclidean)_(hpo|do)_(full|holdout|inductive)_d(\d+)_s(\d+)t(\d+)$")

METHODS = ["hyem_no_gate", "hyem_soft", "hyem_hard", "hyp_noR", "euclid_text", "euclid_kg"]
HEAD_METHODS = ["hyem_no_gate", "hyem_soft"]
LAYERS = ["all", "L-sub", "L-part", "L-zero"]
PROTOCOLS = ["full", "holdout", "inductive"]
GEOMS = ["lorentz", "euclidean"]
METRICS = {"QH_parent_hits10": "hits10", "QH_parent_mrr": "rr"}

# The pre-registered decision cell (see the branch rule in the task spec).
PRIMARY = dict(protocol="inductive", dim=256, method="hyem_soft",
               layer="all", metric="QH_parent_hits10", query_set="inductive_eval")


def geom_family(method: str, layer: str, metric: str, is_primary: bool) -> str:
    """Which Holm family a geometry contrast belongs to.

    One flat family over the whole grid would be ~1150 tests and would reject
    nothing, which is not conservatism but loss of information. The grid is
    therefore partitioned into families that each answer ONE question, and the
    pre-registered cell is its own 2-test family so the branch rule is not
    diluted by exploratory cells it was never meant to depend on.
    """
    if is_primary:
        return "P_primary"                      # 2 tests: the decision itself
    if method not in HEAD_METHODS:
        return "S_geometry_aux"                 # hyp_noR / euclid_* / hyem_hard
    if metric != "QH_parent_hits10":
        return "S_geometry_mrr"
    return "S_geometry_main" if layer == "all" else "S_geometry_strata"


def text_family(layer: str, metric: str) -> str:
    if metric != "QH_parent_hits10":
        return "T_vs_text_mrr"
    return "T_vs_text_main" if layer == "all" else "T_vs_text_strata"


def dataset_context(run: Path) -> dict:
    """Per-(dataset, subset_seed) facts; independent of geometry, protocol, d."""
    meta = load_run(run)
    queries = read_jsonl(run / "queries_test.jsonl")
    qids = [l.strip() for l in open(run / "query_ids_test.txt", encoding="utf-8") if l.strip()]
    for q, qid in zip(queries, qids):
        q["qid"] = qid
    st = stratify_queries(queries, meta["id2name"], "QH")
    layer_of = {qid: s.layer for qid, s in st.items()}

    splits = json.loads((run / "splits.json").read_text(encoding="utf-8"))
    test_nodes = set(splits["test"])
    qh = [q for q in queries if q["type"] == "QH"]
    answerable = {q["qid"] for q in qh
                  if any(p not in test_nodes for p in q.get("pos_ids", []))}
    return {"layer_of": layer_of, "n_qh": len(qh), "answerable": answerable,
            "n_answerable": len(answerable),
            "drop_rate": 1.0 - len(answerable) / max(1, len(qh)),
            "n_nodes": len(json.loads((run / "node2idx.json").read_text())),
            "n_test_nodes": len(test_nodes)}


def collect(gp_root: Path, sseed: int, tseed: int):
    """-> (per_query dict keyed by (ds,geom,proto,dim,method), ctx dict)."""
    ctx: dict[str, dict] = {}
    per_query: dict[tuple, pd.DataFrame] = {}
    for cdir in sorted(gp_root.iterdir()):
        m = GP_RE.match(cdir.name)
        if not m or not (cdir / "timing.json").exists():
            continue
        geom, ds, proto, dim, ss, ts = m.groups()
        if int(ss) != sseed or int(ts) != tseed:
            continue
        dim = int(dim)
        run = cdir / ds / f"5000_seed{ss}"
        if ds not in ctx:
            ctx[ds] = dataset_context(run)
        c = ctx[ds]
        for method in METHODS:
            f = run / "results" / f"per_query_{method}.csv"
            if not f.exists():
                continue
            df = pd.read_csv(f)
            qh = df[df["type"] == "QH"].copy()
            qh["layer"] = qh["qid"].map(c["layer_of"])
            per_query[(ds, geom, proto, dim, method)] = qh.set_index("qid")
    return per_query, ctx


def _paired(a: pd.DataFrame, b: pd.DataFrame, col: str, layer: str,
            restrict: set | None) -> dict | None:
    idx = sorted(set(a.index) & set(b.index))
    if restrict is not None:
        idx = [q for q in idx if q in restrict]
    if layer != "all":
        idx = [q for q in idx if a.loc[q, "layer"] == layer]
    if len(idx) < 2:
        return None
    va = a.loc[idx, col].values.astype(float)
    vb = b.loc[idx, col].values.astype(float)
    dd = paired_bootstrap_diff(va, vb)
    stat, p, nz = wilcoxon_signed_rank(va, vb)
    return {"n": len(idx), "mean_a": float(va.mean()), "mean_b": float(vb.mean()),
            "diff_mean": dd.mean, "diff_lo": dd.lo, "diff_hi": dd.hi,
            "wilcoxon_stat": stat, "p_value": p, "n_nonzero": nz}


def build_tables(per_query, ctx, sseed=0, tseed=0):
    rows, tests_raw = [], []
    dims = sorted({k[3] for k in per_query})

    # ---------------- descriptive table -------------------------------------
    for (ds, geom, proto, dim, method), qh in sorted(per_query.items()):
        ans = ctx[ds]["answerable"]
        for qset, sel in (("all_qh", qh), ("inductive_eval", qh[qh.index.isin(ans)])):
            for lay in LAYERS:
                v = sel if lay == "all" else sel[sel["layer"] == lay]
                for mname, col in METRICS.items():
                    e = bootstrap_ci(v[col].values)
                    rows.append({"geometry": geom, "protocol": proto, "method": method,
                                 "dim": dim, "dataset": ds, "layer": lay,
                                 "query_set": qset, "metric": mname,
                                 "subset_seed": sseed, "train_seed": tseed,
                                 "n": e.n, "mean": e.mean, "lo": e.lo, "hi": e.hi})

    # ---------------- geometry contrasts ------------------------------------
    for ds in sorted(ctx):
        ans = ctx[ds]["answerable"]
        for proto in PROTOCOLS:
            for dim in dims:
                for method in METHODS:
                    a = per_query.get((ds, "lorentz", proto, dim, method))
                    b = per_query.get((ds, "euclidean", proto, dim, method))
                    if a is None or b is None:
                        continue
                    for lay in LAYERS:
                        for mname, col in METRICS.items():
                            r = _paired(a, b, col, lay, ans)
                            if r is None:
                                continue
                            rec = {"dataset": ds, "protocol": proto, "dim": dim,
                                   "method": method, "layer": lay, "metric": mname,
                                   "query_set": "inductive_eval",
                                   "system_a": "lorentz", "system_b": "euclidean",
                                   "subset_seed": sseed, "train_seed": tseed, **r}
                            is_primary = (proto == PRIMARY["protocol"] and dim == PRIMARY["dim"]
                                          and method == PRIMARY["method"]
                                          and lay == PRIMARY["layer"]
                                          and mname == PRIMARY["metric"])
                            tests_raw.append(
                                {"family": geom_family(method, lay, mname, is_primary), **rec})

    # ---------------- each geometry's own gain over euclid_text --------------
    # euclid_text uses no graph supervision, so within a (protocol, dim, ds) cell
    # it is numerically identical across the two geometry arms up to ANN jitter.
    # Reported per arm anyway so the twin reading of +0.163 / +0.170 is explicit.
    for ds in sorted(ctx):
        ans = ctx[ds]["answerable"]
        for geom in GEOMS:
            for proto in PROTOCOLS:
                for dim in dims:
                    ref = per_query.get((ds, geom, proto, dim, "euclid_text"))
                    if ref is None:
                        continue
                    for method in HEAD_METHODS:
                        a = per_query.get((ds, geom, proto, dim, method))
                        if a is None:
                            continue
                        for lay in LAYERS:
                            for mname, col in METRICS.items():
                                r = _paired(a, ref, col, lay, ans)
                                if r is None:
                                    continue
                                tests_raw.append({"family": text_family(lay, mname),
                                                  "dataset": ds,
                                                  "geometry": geom, "protocol": proto, "dim": dim,
                                                  "method": method, "layer": lay, "metric": mname,
                                                  "query_set": "inductive_eval",
                                                  "system_a": f"{geom}:{method}",
                                                  "system_b": f"{geom}:euclid_text",
                                                  "subset_seed": sseed, "train_seed": tseed, **r})

    tdf = pd.DataFrame(tests_raw)
    tests = []
    for fam, df in tdf.groupby("family"):
        df = df.copy()
        h = holm_correction(df["p_value"].values)
        df["p_holm"] = h["p_adjusted"]
        df["reject_holm_0.05"] = h["reject"]
        df["n_tests_in_family"] = h["n_tests"]
        tests.append(df)
    return pd.DataFrame(rows), pd.concat(tests, ignore_index=True)


def verdict(tdf: pd.DataFrame) -> dict:
    """Apply the pre-registered branch rule to the P_primary family."""
    p = tdf[tdf.family == "P_primary"]
    out = {}
    for ds in ("hpo", "do"):
        r = p[p.dataset == ds]
        if not len(r):
            out[ds] = None
            continue
        r = r.iloc[0]
        out[ds] = {"diff": float(r["diff_mean"]), "lo": float(r["diff_lo"]),
                   "hi": float(r["diff_hi"]), "p_holm": float(r["p_holm"]),
                   "significant": bool(r["reject_holm_0.05"]),
                   "sig_positive": bool(r["reject_holm_0.05"] and r["diff_mean"] > 0),
                   "mean_lorentz": float(r["mean_a"]), "mean_euclidean": float(r["mean_b"]),
                   "n": int(r["n"])}
    sig_pos = [ds for ds, v in out.items() if v and v["sig_positive"]]
    any_sig = [ds for ds, v in out.items() if v and v["significant"]]
    if any(v is None for v in out.values()):
        # A missing run is NOT evidence of geometry-neutrality. Refuse to emit a
        # branch rather than let an incomplete matrix decay silently into G0.
        return {"branch": "INCOMPLETE", "sig_positive_datasets": sig_pos,
                "significant_datasets": any_sig, "per_dataset": out,
                "missing": [ds for ds, v in out.items() if v is None]}
    if len(sig_pos) == 2:
        branch = "G1"
    elif len(sig_pos) == 1:
        branch = "G2"
    else:
        branch = "G0"
    return {"branch": branch, "sig_positive_datasets": sig_pos,
            "significant_datasets": any_sig, "per_dataset": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gproto_root", default="data_R1/gproto")
    ap.add_argument("--out_dir", default="../reports/phase2")
    ap.add_argument("--subset_seed", type=int, default=0)
    ap.add_argument("--train_seed", type=int, default=0)
    args = ap.parse_args()

    gp, out = Path(args.gproto_root), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    per_query, ctx = collect(gp, args.subset_seed, args.train_seed)
    print(f"collected {len(per_query)} (dataset,geometry,protocol,dim,method) cells")
    rows, tdf = build_tables(per_query, ctx, args.subset_seed, args.train_seed)

    rows.to_csv(out / "geometry_control_protocols.csv", index=False)
    tdf.to_csv(out / "geometry_control_protocols_tests.csv", index=False)
    print(f"wrote {len(rows)} rows -> {out/'geometry_control_protocols.csv'}")
    print(f"wrote {len(tdf)} rows -> {out/'geometry_control_protocols_tests.csv'}")

    v = verdict(tdf)
    v["context"] = {ds: {k: (len(c[k]) if k == "answerable" else c[k])
                         for k in ("n_qh", "n_answerable", "drop_rate", "n_nodes", "n_test_nodes")}
                    for ds, c in ctx.items()}
    (out / "t213_verdict_seed0.json").write_text(json.dumps(v, indent=2))
    print(json.dumps(v, indent=2))


if __name__ == "__main__":
    main()
