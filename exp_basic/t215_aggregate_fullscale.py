#!/usr/bin/env python
"""T2.15 -- aggregate the full-ontology matrix and the matched 5k matrix.

Two run trees, produced by the SAME runner code path and the SAME encoder
(S-BioBERT / label_def_1syn), differing only in --subset_size:

  data_R1/fullscale     subset_size=20000 -> BFS exhausts the graph == full ontology
  data_R1/fullscale5k   subset_size=5000  -> the BFS prefix used in Block A

Cell naming: <dataset>_<geometry>_<protocol>_d<dim>_s<seed>.

Outputs (reports/phase2/):
  fullscale_results.csv   tidy long, one row per
                          dataset x scale x geometry x protocol x dim x seed x
                          method x layer x metric, with n + bootstrap 95% CI
  fullscale_stats.csv     dataset statistics as actually built
  fullscale_tests.csv     paired Wilcoxon + paired bootstrap, Holm within family
  fullscale_retention.csv M2 gain-retention table
  fullscale_seedagg.csv   mean +- std over seeds per cell

Design notes
------------
*  Seeds change splits.json, hence the query sets differ between seeds. Every
   paired test is therefore run WITHIN a seed and the per-seed p-values are
   combined only by reporting them all; the Holm family is defined over the
   (dataset, comparison) cells at a fixed seed-aggregation, using the pooled
   per-query vectors concatenated across seeds (queries are disjoint across
   seeds' test splits only in part, so we also report the per-seed tests).
*  Under `inductive` a Q-H query whose gold parents are ALL test-split nodes is
   unanswerable (those nodes are not in the index). Such queries are dropped
   from the `inductive_eval` query set so protocols are compared on identical
   queries; `all_qh` keeps them for continuity with Phase 1.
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

NAME_RE = re.compile(r"^(hpo|do)_(lorentz|euclidean)_(full|edge_holdout|inductive)_d(\d+)_s(\d+)$")
METHODS = ["hyem_no_gate", "hyem_soft", "hyem_hard", "hyp_noR", "euclid_text", "euclid_kg"]
HEAD_METHODS = ["hyem_no_gate", "hyem_soft"]
LAYERS = ["all", "L-sub", "L-part", "L-zero"]
PROTOCOLS = ["full", "edge_holdout", "inductive"]
METRICS = {"QH_parent_hits10": "hits10", "QH_parent_mrr": "rr"}

SCALES = {"full": ("data_R1/fullscale", 20000), "5k": ("data_R1/fullscale5k", 5000)}


# --------------------------------------------------------------------------- #
# dataset context / statistics
# --------------------------------------------------------------------------- #
def dataset_context(run: Path) -> dict:
    """Facts that depend only on (dataset, scale, seed), not on the cell."""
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

    edges = pd.read_csv(run / "edges.csv")[["parent", "child"]].values
    node2idx = json.loads((run / "node2idx.json").read_text(encoding="utf-8"))
    test_idx = np.array(sorted(node2idx[n] for n in test_nodes if n in node2idx))
    child_is_test = np.isin(edges[:, 1], test_idx)

    depth = meta["depth"]
    dvals = np.array([int(v) for v in depth.values()])
    parents = meta["parents"]
    n_par = np.array([len(v) for v in parents.values()])
    stats = json.loads((run / "stats.json").read_text(encoding="utf-8"))

    layer_counts = {L: sum(1 for v in layer_of.values() if v == L)
                    for L in ("L-sub", "L-part", "L-zero")}
    return {
        "layer_of": layer_of, "answerable": answerable,
        "stat_row": {
            "n_nodes": int(stats["n_nodes"]), "n_edges": int(stats["n_edges"]),
            "max_depth": int(dvals.max()), "mean_depth": float(dvals.mean()),
            "median_depth": float(np.median(dvals)),
            "frac_depth_ge7": float((dvals >= 7).mean()),
            "n_with_parents": int((n_par >= 1).sum()),
            "n_multi_parent": int((n_par >= 2).sum()),
            "multi_parent_share": float((n_par >= 2).sum() / max(1, len(n_par))),
            "mean_parents": float(n_par.mean()),
            "n_test_nodes": len(test_idx),
            "n_edges_child_test": int(child_is_test.sum()),
            "frac_edges_child_test": float(child_is_test.mean()),
            "n_qh_test": len(qh),
            "n_qh_stratified": len(layer_of),
            "n_answerable_inductive": len(answerable),
            "inductive_drop_rate": 1.0 - len(answerable) / max(1, len(qh)),
            **{f"n_{L}": layer_counts[L] for L in layer_counts},
            **{f"share_{L}": layer_counts[L] / max(1, len(layer_of)) for L in layer_counts},
        },
    }


# --------------------------------------------------------------------------- #
def load_all(root: Path, scale: str, subset: int):
    """-> (rows, per_query, ctx). per_query[(ds,geom,proto,dim,seed,method)] = df."""
    sub = f"{subset}_seed"
    cells = sorted(p for p in root.iterdir()
                   if p.is_dir() and NAME_RE.match(p.name) and (p / "timing.json").exists())
    ctx, per_query, rows = {}, {}, []
    for cdir in cells:
        ds, geom, proto, dim, seed = NAME_RE.match(cdir.name).groups()
        dim, seed = int(dim), int(seed)
        run = cdir / ds / f"{sub}{seed}"
        key = (ds, seed)
        if key not in ctx:
            ctx[key] = dataset_context(run)
        c = ctx[key]
        for method in METHODS:
            f = run / "results" / f"per_query_{method}.csv"
            if not f.exists():
                continue
            df = pd.read_csv(f)
            qh = df[df["type"] == "QH"].copy()
            qh["layer"] = qh["qid"].map(c["layer_of"])
            per_query[(ds, geom, proto, dim, seed, method)] = qh.set_index("qid")
            for qset, sel in (("all_qh", qh),
                              ("inductive_eval", qh[qh["qid"].isin(c["answerable"])])):
                for lay in LAYERS:
                    v = sel if lay == "all" else sel[sel["layer"] == lay]
                    for mname, col in METRICS.items():
                        if len(v) == 0:
                            continue
                        e = bootstrap_ci(v[col].values)
                        rows.append({"dataset": ds, "scale": scale, "geometry": geom,
                                     "protocol": proto, "dim": dim, "seed": seed,
                                     "method": method, "layer": lay, "query_set": qset,
                                     "metric": mname, "n": e.n, "mean": e.mean,
                                     "lo": e.lo, "hi": e.hi})
    return rows, per_query, ctx


def pooled(pq: dict, key_a: tuple, key_b: tuple, seeds, ctx, ds, col, qset, layer=None):
    """Concatenate per-seed paired vectors on the intersection of qids."""
    # keys arrive as (scale, ds, geom, proto, dim, method); the store is keyed
    # (scale, ds, geom, proto, dim, seed, method), so splice the seed in at 5.
    va, vb = [], []
    for s in seeds:
        a = pq.get(key_a[:5] + (s,) + key_a[5:])
        b = pq.get(key_b[:5] + (s,) + key_b[5:])
        if a is None or b is None:
            continue
        idx = sorted(set(a.index) & set(b.index))
        scale = key_a[0]
        if qset == "inductive_eval":
            idx = [q for q in idx if q in ctx[(scale, ds, s)]["answerable"]]
        if layer:
            lay = ctx[(scale, ds, s)]["layer_of"]
            idx = [q for q in idx if lay.get(q) == layer]
        if not idx:
            continue
        va.append(a.loc[idx, col].values)
        vb.append(b.loc[idx, col].values)
    if not va:
        return None, None
    return np.concatenate(va), np.concatenate(vb)


def paired_row(va, vb, **meta):
    dd = paired_bootstrap_diff(va, vb)
    stat, p, nz = wilcoxon_signed_rank(va, vb)
    return {**meta, "n": len(va), "mean_a": float(np.mean(va)), "mean_b": float(np.mean(vb)),
            "diff_mean": dd.mean, "diff_lo": dd.lo, "diff_hi": dd.hi,
            "wilcoxon_stat": stat, "p_value": p, "n_nonzero": nz}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="CAST_ROOT/reports/phase2")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows, PQ, CTX = [], {}, {}
    stat_rows = []
    for scale, (root, subset) in SCALES.items():
        root = Path(root)
        if not root.exists():
            print(f"[warn] missing {root}, skipping scale={scale}")
            continue
        r, pq, ctx = load_all(root, scale, subset)
        all_rows += r
        for k, v in pq.items():
            PQ[(scale,) + k] = v
        for k, v in ctx.items():
            CTX[(scale,) + k] = v
            stat_rows.append({"scale": scale, "dataset": k[0], "seed": k[1],
                              "subset_size": subset, **v["stat_row"]})

    res = pd.DataFrame(all_rows)
    res.to_csv(out_dir / "fullscale_results.csv", index=False)
    print(f"[write] fullscale_results.csv  {len(res)} rows")

    st = pd.DataFrame(stat_rows).sort_values(["dataset", "scale", "seed"])
    st.to_csv(out_dir / "fullscale_stats.csv", index=False)
    print(f"[write] fullscale_stats.csv    {len(st)} rows")

    # ---------------- mean +- std over seeds ---------------------------------
    agg = (res.groupby(["dataset", "scale", "geometry", "protocol", "dim",
                        "method", "layer", "query_set", "metric"])
              .agg(n_seeds=("mean", "size"), mean_over_seeds=("mean", "mean"),
                   std_over_seeds=("mean", "std"), n_queries_mean=("n", "mean"),
                   ci_lo_mean=("lo", "mean"), ci_hi_mean=("hi", "mean"))
              .reset_index())
    agg.to_csv(out_dir / "fullscale_seedagg.csv", index=False)
    print(f"[write] fullscale_seedagg.csv  {len(agg)} rows")

    seeds = sorted(res["seed"].unique())
    scales = sorted(res["scale"].unique())
    datasets = sorted(res["dataset"].unique())

    tests = []

    # ---- family S3: lorentz - euclidean, per protocol/dim/scale -------------
    # Reported per seed AND pooled. Requested by the coordinator after T2.16
    # found a single-seed DO-full geometry effect with a CI excluding zero: a
    # pooled-only table cannot distinguish "one seed flips sign" from "the
    # dataset genuinely differs", and under the pre-registered branch rule a
    # dataset-dependent positive effect is G2, not G0.
    fam = []
    for scale in scales:
        for ds in datasets:
            for proto in PROTOCOLS:
                for dim in (32, 256):
                    for method in HEAD_METHODS:
                        for mname, col in METRICS.items():
                            ka = (scale, ds, "lorentz", proto, dim)
                            kb = (scale, ds, "euclidean", proto, dim)
                            for sgrp in [[s] for s in seeds] + [list(seeds)]:
                                va, vb = pooled(PQ, ka + (method,), kb + (method,), sgrp,
                                                CTX, ds, col, "inductive_eval")
                                if va is None:
                                    continue
                                fam.append(paired_row(
                                    va, vb, family="S3_geometry", scale=scale, dataset=ds,
                                    protocol=proto, dim=dim, method=method, metric=mname,
                                    query_set="inductive_eval",
                                    seed=(sgrp[0] if len(sgrp) == 1 else "pooled"),
                                    system_a="lorentz", system_b="euclidean"))
    tests += fam

    # ---- family DIM: d256 - d32, per geometry/protocol/scale ---------------
    fam = []
    for scale in scales:
        for ds in datasets:
            for geom in ("lorentz", "euclidean"):
                for proto in PROTOCOLS:
                    for method in HEAD_METHODS:
                        for mname, col in METRICS.items():
                            ka = (scale, ds, geom, proto, 256)
                            kb = (scale, ds, geom, proto, 32)
                            for sgrp in [[s] for s in seeds] + [list(seeds)]:
                                va, vb = pooled(PQ, ka + (method,), kb + (method,), sgrp,
                                                CTX, ds, col, "inductive_eval")
                                if va is None:
                                    continue
                                fam.append(paired_row(
                                    va, vb, family="M2_dim", scale=scale, dataset=ds,
                                    geometry=geom, protocol=proto, method=method,
                                    metric=mname, query_set="inductive_eval",
                                    seed=(sgrp[0] if len(sgrp) == 1 else "pooled"),
                                    system_a="d256", system_b="d32"))
    tests += fam

    # ---- family SCALE: full - 5k (unpaired: different query sets) -----------
    # Queries at 5k are a strict subset of the full-ontology node set only in
    # terms of node ids; the test SPLIT differs, so this is an unpaired
    # comparison. We report each side's bootstrap CI and a difference-of-means
    # CI from independent bootstraps rather than a paired test.
    scale_rows = []
    if len(scales) == 2:
        for ds in datasets:
            for geom in ("lorentz", "euclidean"):
                for proto in PROTOCOLS:
                    for dim in (32, 256):
                        for method in HEAD_METHODS + ["euclid_text"]:
                            for mname, col in METRICS.items():
                                acc = {}
                                for scale in ("full", "5k"):
                                    vv = []
                                    for s in seeds:
                                        d = PQ.get((scale, ds, geom, proto, dim, s, method))
                                        if d is None:
                                            continue
                                        idx = [q for q in d.index
                                               if q in CTX[(scale, ds, s)]["answerable"]]
                                        vv.append(d.loc[idx, col].values)
                                    if vv:
                                        acc[scale] = np.concatenate(vv)
                                if len(acc) != 2:
                                    continue
                                a, b = acc["full"], acc["5k"]
                                ea, eb = bootstrap_ci(a), bootstrap_ci(b)
                                rng = np.random.default_rng(12345)
                                bd = np.array([
                                    rng.choice(a, len(a), replace=True).mean()
                                    - rng.choice(b, len(b), replace=True).mean()
                                    for _ in range(2000)])
                                scale_rows.append({
                                    "family": "SCALE_full_vs_5k", "dataset": ds,
                                    "geometry": geom, "protocol": proto, "dim": dim,
                                    "method": method, "metric": mname,
                                    "query_set": "inductive_eval",
                                    "n_full": len(a), "n_5k": len(b),
                                    "mean_full": float(a.mean()), "full_lo": ea.lo,
                                    "full_hi": ea.hi, "mean_5k": float(b.mean()),
                                    "k5_lo": eb.lo, "k5_hi": eb.hi,
                                    "diff_mean": float(a.mean() - b.mean()),
                                    "diff_lo": float(np.percentile(bd, 2.5)),
                                    "diff_hi": float(np.percentile(bd, 97.5))})
        pd.DataFrame(scale_rows).to_csv(out_dir / "fullscale_scale_compare.csv", index=False)
        print(f"[write] fullscale_scale_compare.csv {len(scale_rows)} rows")

    tdf = pd.DataFrame(tests)
    if tdf.empty:
        print("[warn] no paired comparisons available yet; stopping after CSVs")
        return
    # Holm within (family, scale, metric, method) -- the natural report families
    tdf["p_holm"] = np.nan
    tdf["reject_holm"] = False
    # Holm inside each (family, scale, metric, method, seed) block: per-seed
    # blocks are corrected separately from the pooled block, so adding the
    # per-seed rows never inflates the pooled family size.
    for keys, g in tdf.groupby(["family", "scale", "metric", "method", "seed"]):
        h = holm_correction(g["p_value"].values)
        tdf.loc[g.index, "p_holm"] = h["p_adjusted"]
        tdf.loc[g.index, "reject_holm"] = h["reject"]
    tdf.to_csv(out_dir / "fullscale_tests.csv", index=False)
    print(f"[write] fullscale_tests.csv    {len(tdf)} rows")

    # ---- seed-level view of S3 ---------------------------------------------
    # A two-sided Wilcoxon over n=3 seeds cannot return p < 2/2^3 = 0.25, so
    # seed-level significance is impossible by construction. We therefore report
    # (a) the per-seed per-query paired CIs, (b) the mean/std/range of the three
    # per-seed differences, and (c) sign consistency; genuine significance is
    # taken from the per-query tests inside each seed, checked for a consistent
    # sign across seeds.
    sd = tdf[(tdf.family == "S3_geometry") & (tdf.seed != "pooled")].copy()
    sd["seed"] = sd["seed"].astype(int)
    con = []
    for keys, g in sd.groupby(["scale", "dataset", "protocol", "dim", "method", "metric"]):
        dm = g["diff_mean"].values
        pooled_row = tdf[(tdf.family == "S3_geometry") & (tdf.seed == "pooled")
                         & (tdf.scale == keys[0]) & (tdf.dataset == keys[1])
                         & (tdf.protocol == keys[2]) & (tdf.dim == keys[3])
                         & (tdf.method == keys[4]) & (tdf.metric == keys[5])]
        con.append({
            "scale": keys[0], "dataset": keys[1], "protocol": keys[2], "dim": keys[3],
            "method": keys[4], "metric": keys[5], "n_seeds": len(dm),
            "diff_per_seed": ";".join(f"{v:+.4f}" for v in dm),
            "diff_seedmean": float(dm.mean()), "diff_seedstd": float(dm.std(ddof=1)),
            "diff_min": float(dm.min()), "diff_max": float(dm.max()),
            "n_seeds_positive": int((dm > 0).sum()), "n_seeds_negative": int((dm < 0).sum()),
            "sign_consistent": bool((dm > 0).all() or (dm < 0).all()),
            "n_seeds_CI_excludes_zero": int(((g["diff_lo"] > 0) | (g["diff_hi"] < 0)).sum()),
            "n_seeds_holm_reject": int(g["reject_holm"].sum()),
            "pooled_diff": float(pooled_row["diff_mean"].iloc[0]) if len(pooled_row) else np.nan,
            "pooled_lo": float(pooled_row["diff_lo"].iloc[0]) if len(pooled_row) else np.nan,
            "pooled_hi": float(pooled_row["diff_hi"].iloc[0]) if len(pooled_row) else np.nan,
            "pooled_p_holm": float(pooled_row["p_holm"].iloc[0]) if len(pooled_row) else np.nan,
            "wilcoxon_p_floor_over_seeds": 2.0 / 2.0 ** len(dm),
            "underpowered_by_construction": True,
        })
    pd.DataFrame(con).to_csv(out_dir / "fullscale_s3_perseed.csv", index=False)
    print(f"[write] fullscale_s3_perseed.csv {len(con)} rows")

    # ---- M2 retention: (d256-d32 gain under P) / (gain under full) ---------
    ret = []
    g = tdf[(tdf.family == "M2_dim")]
    for (scale, ds, geom, method, metric, seed), sub in g.groupby(
            ["scale", "dataset", "geometry", "method", "metric", "seed"]):
        base = sub[sub.protocol == "full"]
        if base.empty:
            continue
        g0 = float(base["diff_mean"].iloc[0])
        for proto in ("edge_holdout", "inductive"):
            r = sub[sub.protocol == proto]
            if r.empty:
                continue
            gp = float(r["diff_mean"].iloc[0])
            ret.append({"scale": scale, "dataset": ds, "geometry": geom, "method": method,
                        "metric": metric, "seed": seed, "protocol": proto,
                        "gain_full": g0, "gain_protocol": gp,
                        "retention": gp / g0 if abs(g0) > 1e-9 else np.nan,
                        "gain_full_lo": float(base["diff_lo"].iloc[0]),
                        "gain_full_hi": float(base["diff_hi"].iloc[0]),
                        "gain_protocol_lo": float(r["diff_lo"].iloc[0]),
                        "gain_protocol_hi": float(r["diff_hi"].iloc[0]),
                        "p_protocol_holm": float(r["p_holm"].iloc[0])})
    rdf = pd.DataFrame(ret)
    rdf.to_csv(out_dir / "fullscale_retention.csv", index=False)
    print(f"[write] fullscale_retention.csv {len(rdf)} rows")


if __name__ == "__main__":
    main()
