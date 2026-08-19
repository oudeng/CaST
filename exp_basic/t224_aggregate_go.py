#!/usr/bin/env python
"""T2.24 -- aggregate the GO matrix and put it beside HPO and DO.

One code path produces the GO rows and the HPO/DO reference rows, so the
three-ontology comparison is exact rather than transcribed. HPO/DO cells are
read (never written) from T2.15's `data_R1/fullscale`; GO cells from
`data_R1/go`.

The decision this task exists to make is a single contrast, the same one that
produced the Phase-2 claim:

    hyem_no_gate  -  euclid_text        (pure structural branch vs plain text
                                         index), Q-H Parent Hits@10, per
                                         lexical stratum, `inductive` protocol,
                                         full ontology scale.

Everything is per-query paired, bootstrapped (B=10000, seed=12345), and Holm
corrected inside (metric, query_set, layer) families.

Output: reports/phase2/ontology_go.csv, tidy long, one row per
(section, dataset, geometry, protocol, dim, seed, method|contrast, layer,
 query_set, metric) with n and a 95% CI.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hyem.eval.stats import (bootstrap_ci, holm_correction, paired_bootstrap_diff,
                             wilcoxon_signed_rank)
from hyem.eval.stratify import load_run, stratify_queries
from hyem.io import read_jsonl

TREES = {
    "go": ("data_R1/go", re.compile(r"^go_(lorentz|euclidean)_(full|inductive|edge_holdout)_d(\d+)_s(\d+)$"), 60000),
    "hpo": ("data_R1/fullscale", re.compile(r"^hpo_(lorentz|euclidean)_(full|inductive|edge_holdout)_d(\d+)_s(\d+)$"), 20000),
    "do": ("data_R1/fullscale", re.compile(r"^do_(lorentz|euclidean)_(full|inductive|edge_holdout)_d(\d+)_s(\d+)$"), 20000),
}
METHODS = ["hyem_no_gate", "hyem_soft", "hyp_noR", "euclid_text", "euclid_kg"]
LAYERS = ["all", "L-sub", "L-part", "L-zero"]
METRICS = {"QH_parent_hits10": "hits10", "QH_parent_mrr": "rr"}
CONTRASTS = [("hyem_no_gate", "euclid_text"), ("hyem_soft", "euclid_text")]

COLS = ["section", "dataset", "geometry", "protocol", "dim", "seed", "method",
        "layer", "query_set", "metric", "n", "mean", "lo", "hi",
        "mean_a", "mean_b", "diff_mean", "diff_lo", "diff_hi",
        "p_value", "p_holm", "reject_holm", "note"]


def run_context(run: Path) -> dict:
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

    cnt = Counter(layer_of.values())
    n = max(1, len(layer_of))
    return {"layer_of": layer_of, "answerable": answerable,
            "n_qh": len(qh), "layer_counts": dict(cnt),
            "layer_shares": {k: v / n for k, v in cnt.items()},
            "n_test_nodes": len(test_nodes),
            "inductive_drop_rate": 1.0 - len(answerable) / max(1, len(qh))}


def collect(repo: Path, datasets):
    rows, PQ, CTX = [], {}, {}
    for ds in datasets:
        root_rel, pat, subset = TREES[ds]
        root = repo / root_rel
        if not root.exists():
            print(f"[warn] {root} missing")
            continue
        cells = sorted(p for p in root.iterdir()
                       if p.is_dir() and pat.match(p.name) and (p / "timing.json").exists())
        for cdir in cells:
            geom, proto, dim, seed = pat.match(cdir.name).groups()
            dim, seed = int(dim), int(seed)
            run = cdir / ds / f"{subset}_seed{seed}"
            if (ds, seed) not in CTX:
                CTX[(ds, seed)] = run_context(run)
            c = CTX[(ds, seed)]
            for method in METHODS:
                f = run / "results" / f"per_query_{method}.csv"
                if not f.exists():
                    continue
                df = pd.read_csv(f)
                qh = df[df["type"] == "QH"].copy()
                qh["layer"] = qh["qid"].map(c["layer_of"])
                PQ[(ds, geom, proto, dim, seed, method)] = qh.set_index("qid")
                for qset, sel in (("all_qh", qh),
                                  ("inductive_eval", qh[qh["qid"].isin(c["answerable"])])):
                    for lay in LAYERS:
                        v = sel if lay == "all" else sel[sel["layer"] == lay]
                        if len(v) == 0:
                            continue
                        for mname, col in METRICS.items():
                            e = bootstrap_ci(v[col].values)
                            rows.append({"section": "result", "dataset": ds, "geometry": geom,
                                         "protocol": proto, "dim": dim, "seed": seed,
                                         "method": method, "layer": lay, "query_set": qset,
                                         "metric": mname, "n": e.n, "mean": e.mean,
                                         "lo": e.lo, "hi": e.hi})
            print(f"[load] {cdir.name}")
    return rows, PQ, CTX


def paired(PQ, CTX, ds, geom, proto, dim, seeds, a, b, col, qset, layer):
    va, vb = [], []
    for s in seeds:
        A = PQ.get((ds, geom, proto, dim, s, a))
        B = PQ.get((ds, geom, proto, dim, s, b))
        if A is None or B is None:
            continue
        idx = sorted(set(A.index) & set(B.index))
        c = CTX[(ds, s)]
        if qset == "inductive_eval":
            idx = [q for q in idx if q in c["answerable"]]
        if layer != "all":
            idx = [q for q in idx if c["layer_of"].get(q) == layer]
        if not idx:
            continue
        va.append(A.loc[idx, col].values)
        vb.append(B.loc[idx, col].values)
    if not va:
        return None, None
    return np.concatenate(va), np.concatenate(vb)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="CAST_ROOT/code_HyEm")
    ap.add_argument("--out_dir", default="CAST_ROOT/reports/phase2")
    ap.add_argument("--datasets", nargs="+", default=["go", "hpo", "do"])
    args = ap.parse_args()
    repo, out = Path(args.repo), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows, PQ, CTX = collect(repo, args.datasets)

    # ---- section: strata composition of the generated Q-H test queries ------
    for (ds, seed), c in sorted(CTX.items()):
        for lay in ["L-sub", "L-part", "L-zero"]:
            rows.append({"section": "strata", "dataset": ds, "seed": seed, "layer": lay,
                         "metric": "share", "n": c["n_qh"],
                         "mean": c["layer_shares"].get(lay, 0.0),
                         "note": f"count={c['layer_counts'].get(lay, 0)}"})
        rows.append({"section": "strata", "dataset": ds, "seed": seed, "layer": "all",
                     "metric": "inductive_drop_rate", "n": c["n_qh"],
                     "mean": c["inductive_drop_rate"],
                     "note": f"n_test_nodes={c['n_test_nodes']}"})

    # ---- section: ontology statistics (from the stats script's raw table) ---
    raw = out / "_t224_ontology_stats_raw.csv"
    if raw.exists():
        st = pd.read_csv(raw)
        skip = {"dataset", "file", "root_ids", "md5", "sha256", "data_version",
                "format_version", "n_obsolete_dropped"}
        for _, r in st.iterrows():
            for k in st.columns:
                if k in skip or pd.isna(r[k]):
                    continue
                rows.append({"section": "stats", "dataset": r["dataset"], "metric": k,
                             "mean": float(r[k]),
                             "note": f"data_version={r['data_version']};md5={r['md5']}"})
            rows.append({"section": "stats", "dataset": r["dataset"], "metric": "root_ids",
                         "note": r["root_ids"]})

    # ---- section: contrasts -------------------------------------------------
    seeds = sorted({k[4] for k in PQ})
    tests = []
    for ds in args.datasets:
        for geom in ("lorentz", "euclidean"):
            for proto in ("inductive", "full"):
                for dim in sorted({k[3] for k in PQ if k[0] == ds}):
                    for a, b in CONTRASTS:
                        for qset in ("all_qh", "inductive_eval"):
                            for lay in LAYERS:
                                for mname, col in METRICS.items():
                                    for sgrp in [[s] for s in seeds] + [list(seeds)]:
                                        va, vb = paired(PQ, CTX, ds, geom, proto, dim,
                                                        sgrp, a, b, col, qset, lay)
                                        if va is None or len(va) == 0:
                                            continue
                                        dd = paired_bootstrap_diff(va, vb)
                                        stat, p, nz = wilcoxon_signed_rank(va, vb)
                                        tests.append({
                                            "section": "contrast", "dataset": ds,
                                            "geometry": geom, "protocol": proto, "dim": dim,
                                            "seed": (sgrp[0] if len(sgrp) == 1 else "pooled"),
                                            "method": f"{a}-{b}", "layer": lay,
                                            "query_set": qset, "metric": mname,
                                            "n": len(va), "mean_a": float(np.mean(va)),
                                            "mean_b": float(np.mean(vb)),
                                            "diff_mean": dd.mean, "diff_lo": dd.lo,
                                            "diff_hi": dd.hi, "p_value": p,
                                            "note": f"n_nonzero={nz}"})
    tdf = pd.DataFrame(tests)
    if not tdf.empty:
        tdf["p_holm"] = np.nan
        tdf["reject_holm"] = False
        for _, g in tdf.groupby(["dataset", "metric", "query_set", "layer", "seed", "method"]):
            h = holm_correction(g["p_value"].values)
            tdf.loc[g.index, "p_holm"] = h["p_adjusted"]
            tdf.loc[g.index, "reject_holm"] = h["reject"]
        rows += tdf.to_dict("records")

    df = pd.DataFrame(rows)
    for c in COLS:
        if c not in df.columns:
            df[c] = np.nan
    df = df[COLS].sort_values(["section", "dataset", "metric", "protocol", "dim",
                               "geometry", "layer", "seed"], na_position="last")
    df.to_csv(out / "ontology_go.csv", index=False)
    print(f"[write] ontology_go.csv  {len(df)} rows")

    # ---- console: the decision ---------------------------------------------
    if not tdf.empty:
        key = tdf[(tdf.method == "hyem_no_gate-euclid_text") & (tdf.seed == "pooled")
                  & (tdf.metric == "QH_parent_hits10") & (tdf.query_set == "all_qh")
                  & (tdf.protocol == "inductive") & (tdf.layer.isin(["all", "L-zero"]))]
        print("\n=== struct branch - text index, Q-H Parent Hits@10, inductive, pooled seeds ===")
        print(key[["dataset", "geometry", "dim", "layer", "n", "mean_a", "mean_b",
                   "diff_mean", "diff_lo", "diff_hi", "p_holm", "reject_holm"]]
              .to_string(index=False))


if __name__ == "__main__":
    main()
