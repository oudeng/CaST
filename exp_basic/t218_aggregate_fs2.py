#!/usr/bin/env python
"""T2.18 -- the full-ontology capacity curve for all four structural families.

Sources (all built by the SAME runner code path, the SAME encoder
S-BioBERT / label_def_1syn, and the SAME seed convention
subset_seed = train_seed = s in {0,1,2}):

  scale "full"  (subset_size = 20000 -> BFS exhausts the graph)
      data_R1/fullscale   T2.15   margin_lorentz / margin_euclid, d in {32, 256}
                                  (+ transe_kg and the text baseline per cell)
      data_R1/fs2         T2.18   margin_lorentz / margin_euclid, d in {64, 128}
                                  rwalk, d in {32, 64, 128, 256}
  scale "5k"    (subset_size = 5000)
      data_R1/rwalk       T2.19   all four families, d in {32, 64, 128, 256}

The two full-scale trees share one 01-03 base per (dataset, seed): the T2.18
runner hard-links T2.15's `data_R1/fullscale/_base`. So within a
(dataset, protocol, seed) every full-scale family is evaluated on a
BIT-IDENTICAL query set, and per-query paired tests between families -- and
between T2.18 and T2.15 cells -- are exact.

Families
  margin_lorentz  margin-ranking twin, hyperbolic  (the paper's model)
  margin_euclid   margin-ranking twin, Euclidean   (T2.1's equal-capacity twin)
  rwalk           DeepWalk / node2vec(p=q=1) + SGNS, untuned published defaults
  transe_kg       R0's `euclid_kg`; produced inside every cell, read once
  text_baseline   `euclid_text`; no structural embedding at all (d-independent)

Outputs
  reports/phase2/fullscale_capacity_curve.csv     tidy long, one row per
      family x dataset x scale x protocol x dim x seed x method x layer x
      metric x query_set, with n + percentile bootstrap 95% CI
  reports/phase2/fullscale_capacity_seedagg.csv   seed-level aggregate
  reports/phase2/fullscale_capacity_scale.csv     5k -> full change per family
  data_R1/fs2/fullscale_capacity_tests.csv        per-query paired contrasts
      within a seed (bootstrap CI of the paired difference + Wilcoxon + Holm)
  data_R1/fs2/fullscale_capacity_crossover.csv    the lorentz-vs-twin sign flip

Query sets
  all_qh          every stratifiable Q-H test query (the T2.19 convention, so
                  the 5k numbers here are the published T2.19 numbers)
  inductive_eval  under `inductive`, Q-H queries whose gold parents are ALL in
                  the test split are unanswerable (not in the index). Dropping
                  them gives T2.15's `inductive_eval` set; emitted as a
                  sensitivity check, never as the headline.
"""
from __future__ import annotations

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

REPORTS = Path("../reports/phase2")
FS2 = Path("data_R1/fs2")

LAYERS = ["all", "L-sub", "L-part", "L-zero"]
QH_METRICS = [("QH_parent_hits10", "hits10"), ("QH_parent_mrr", "rr")]
BRANCHES = {"hyem_no_gate": "structural", "hyem_soft": "routed"}
FAMILIES = ["margin_lorentz", "margin_euclid", "rwalk", "transe_kg"]

# cell-name grammars of the three source trees
RE_FULLSCALE = re.compile(r"^(hpo|do)_(lorentz|euclidean)_(full|edge_holdout|inductive)"
                          r"_d(\d+)_s(\d+)$")
RE_FS2 = re.compile(r"^(margin_lorentz|margin_euclid|rwalk)_(hpo|do)_(full|inductive)"
                    r"_d(\d+)_s(\d+)$")
RE_RWALK = re.compile(r"^(margin_lorentz|margin_euclid|rwalk)_(hpo|do)_(full|inductive)"
                      r"_d(\d+)_s(\d+)t(\d+)$")
GEOM2FAM = {"lorentz": "margin_lorentz", "euclidean": "margin_euclid"}


# --------------------------------------------------------------------------- #
# discovery
# --------------------------------------------------------------------------- #
def discover() -> dict:
    """{(family, dataset, scale, protocol, dim, seed): run_dir}."""
    cells = {}

    root = Path("data_R1/fullscale")
    for p in sorted(root.iterdir()) if root.is_dir() else []:
        m = RE_FULLSCALE.match(p.name) if p.is_dir() else None
        if not m or not (p / "timing.json").exists():
            continue
        ds, geom, proto, dim, s = m.groups()
        if proto == "edge_holdout":
            continue
        cells[(GEOM2FAM[geom], ds, "full", proto, int(dim), int(s))] = \
            p / ds / f"20000_seed{s}"

    for p in sorted(FS2.iterdir()) if FS2.is_dir() else []:
        m = RE_FS2.match(p.name) if p.is_dir() else None
        if not m or not (p / "timing.json").exists():
            continue
        fam, ds, proto, dim, s = m.groups()
        cells[(fam, ds, "full", proto, int(dim), int(s))] = p / ds / f"20000_seed{s}"

    root = Path("data_R1/rwalk")
    for p in sorted(root.iterdir()) if root.is_dir() else []:
        m = RE_RWALK.match(p.name) if p.is_dir() else None
        if not m or not (p / "timing.json").exists():
            continue
        fam, ds, proto, dim, s, t = m.groups()
        if s != t:
            continue
        cells[(fam, ds, "5k", proto, int(dim), int(s))] = p / ds / f"5000_seed{s}"
    return cells


def context(run: Path) -> dict:
    """Stratum of every Q-H test query + the answerable subset, for one base."""
    meta = load_run(run)
    queries = read_jsonl(run / "queries_test.jsonl")
    qids = [l.strip() for l in open(run / "query_ids_test.txt", encoding="utf-8") if l.strip()]
    for q, qid in zip(queries, qids):
        q["qid"] = qid
    st = stratify_queries(queries, meta["id2name"], "QH")
    layer_of = {qid: s.layer for qid, s in st.items()}
    test_nodes = set(json.loads((run / "splits.json").read_text(encoding="utf-8"))["test"])
    answerable = {q["qid"] for q in queries if q["type"] == "QH"
                  and any(p not in test_nodes for p in q.get("pos_ids", []))}
    n_nodes = sum(1 for _ in open(run / "node_ids.txt", encoding="utf-8"))
    n_edges = len(pd.read_csv(run / "edges.csv"))
    return {"layer_of": layer_of, "answerable": answerable,
            "n_nodes": n_nodes, "n_edges": n_edges}


def qh_vals(df, ctx, layer, qset, col):
    qh = df[df["type"] == "QH"].copy()
    qh = qh[qh["qid"].isin(ctx["layer_of"])]
    qh["layer"] = qh["qid"].map(ctx["layer_of"])
    if layer != "all":
        qh = qh[qh["layer"] == layer]
    if qset == "inductive_eval":
        qh = qh[qh["qid"].isin(ctx["answerable"])]
    qh = qh.sort_values("qid")
    return qh[col].to_numpy(float), list(qh["qid"])


# --------------------------------------------------------------------------- #
def main() -> None:
    cells = discover()
    print(f"[cells] {len(cells)} finished")
    for scale in ("full", "5k"):
        for fam in FAMILIES[:3]:
            n = sum(1 for k in cells if k[0] == fam and k[2] == scale)
            print(f"   {scale:5s} {fam:15s} {n:3d} cells")

    # ---- context per (dataset, scale, seed): one base serves every cell -----
    ctxs = {}
    for (fam, ds, scale, proto, dim, s), run in cells.items():
        if (ds, scale, s) in ctxs:
            continue
        ctxs[(ds, scale, s)] = context(run)
    for k in sorted(ctxs):
        c = ctxs[k]
        cnt = pd.Series(list(c["layer_of"].values())).value_counts().to_dict()
        print(f"  [{k[0]} {k[1]} seed{k[2]}] {c['n_nodes']} nodes / {c['n_edges']} edges; "
              f"n_qh={len(c['layer_of'])} answerable={len(c['answerable'])} strata {cnt}")

    # ---- per-query frames ---------------------------------------------------
    pq = {}
    for key, run in cells.items():
        for meth in list(BRANCHES) + ["euclid_kg", "euclid_text"]:
            f = run / "results" / f"per_query_{meth}.csv"
            if f.exists():
                pq[key + (meth,)] = pd.read_csv(f)

    rows = []

    def emit(fam, ds, scale, proto, dim, seed, method, layer, metric, qset, vals, branch, params):
        e = bootstrap_ci(vals)
        rows.append({"family": fam, "dataset": ds, "scale": scale, "protocol": proto,
                     "dim": dim, "seed": seed, "method": method, "layer": layer,
                     "metric": metric, "query_set": qset, "branch": branch,
                     "n": e.n, "mean": e.mean, "lo": e.lo, "hi": e.hi, "params": params})

    for key, run in sorted(cells.items()):
        fam, ds, scale, proto, dim, s = key
        ctx = ctxs[(ds, scale, s)]
        qsets = ["all_qh"] + (["inductive_eval"] if proto == "inductive" else [])
        for meth, branch in BRANCHES.items():
            if key + (meth,) not in pq:
                continue
            df = pq[key + (meth,)]
            for mkey, col in QH_METRICS:
                for layer in LAYERS:
                    for qset in qsets:
                        v, _ = qh_vals(df, ctx, layer, qset, col)
                        if v.size:
                            emit(fam, ds, scale, proto, dim, s, meth, layer, mkey, qset,
                                 v, branch, ctx["n_nodes"] * dim)
        # transe_kg: `euclid_kg` is trained inside every cell and is identical
        # across families at a fixed (ds, scale, proto, dim, seed); read it once
        # from the margin_lorentz cell.
        if fam == "margin_lorentz" and key + ("euclid_kg",) in pq:
            df = pq[key + ("euclid_kg",)]
            for mkey, col in QH_METRICS:
                for layer in LAYERS:
                    for qset in qsets:
                        v, _ = qh_vals(df, ctx, layer, qset, col)
                        if v.size:
                            emit("transe_kg", ds, scale, proto, dim, s, "hyem_no_gate",
                                 layer, mkey, qset, v, "structural", ctx["n_nodes"] * dim)
        # text_baseline: no structural embedding, so dim is meaningless -> 0.
        if fam == "margin_lorentz" and dim == 32 and key + ("euclid_text",) in pq:
            df = pq[key + ("euclid_text",)]
            for mkey, col in QH_METRICS:
                for layer in LAYERS:
                    for qset in qsets:
                        v, _ = qh_vals(df, ctx, layer, qset, col)
                        if v.size:
                            emit("text_baseline", ds, scale, proto, 0, s, "hyem_no_gate",
                                 layer, mkey, qset, v, "text", 0)

    tidy = pd.DataFrame(rows).sort_values(
        ["metric", "dataset", "scale", "protocol", "query_set", "layer", "family", "dim", "seed"])
    REPORTS.mkdir(parents=True, exist_ok=True)
    tidy.to_csv(REPORTS / "fullscale_capacity_curve.csv", index=False)
    print(f"wrote {len(tidy)} rows -> {REPORTS/'fullscale_capacity_curve.csv'}")

    # ---- seed-level aggregate ----------------------------------------------
    grp = ["family", "dataset", "scale", "protocol", "dim", "method", "layer",
           "metric", "query_set", "branch"]
    agg = []
    for key, g in tidy.groupby(grp, dropna=False):
        v = g["mean"].to_numpy(float)
        e = bootstrap_ci(v)
        rec = dict(zip(grp, key))
        rec.update({"n_seeds": int(v.size), "mean": float(v.mean()),
                    "std": float(v.std(ddof=1)) if v.size > 1 else np.nan,
                    "ci_lo": e.lo, "ci_hi": e.hi,
                    "min": float(v.min()), "max": float(v.max()),
                    "n_queries_mean": float(g["n"].mean()),
                    "wilcoxon_p_floor": 2.0 / (2.0 ** v.size)})
        agg.append(rec)
    aggdf = pd.DataFrame(agg).sort_values(
        ["metric", "dataset", "scale", "protocol", "query_set", "layer", "family", "dim"])
    aggdf.to_csv(REPORTS / "fullscale_capacity_seedagg.csv", index=False)
    print(f"wrote {len(aggdf)} rows -> {REPORTS/'fullscale_capacity_seedagg.csv'}")

    # ---- per-query paired contrasts, within a seed --------------------------
    def frame_of(fam, ds, scale, proto, dim, s):
        if fam == "transe_kg":
            for f2 in ("margin_lorentz", "margin_euclid", "rwalk"):
                k = (f2, ds, scale, proto, dim, s, "euclid_kg")
                if k in pq:
                    return pq[k]
            return None
        if fam == "text_baseline":
            for f2 in ("margin_lorentz", "margin_euclid", "rwalk"):
                for d2 in (32, 64, 128, 256):
                    k = (f2, ds, scale, proto, d2, s, "euclid_text")
                    if k in pq:
                        return pq[k]
            return None
        return pq.get((fam, ds, scale, proto, dim, s, "hyem_no_gate"))

    contrasts = [("margin_lorentz", "margin_euclid"),   # the geometry sign flip
                 ("rwalk", "margin_lorentz"),           # DeepWalk vs the paper
                 ("rwalk", "margin_euclid"),
                 ("rwalk", "transe_kg"),
                 ("rwalk", "text_baseline"),
                 ("margin_lorentz", "text_baseline")]
    keys = sorted({(ds, scale, proto, dim, s) for (_, ds, scale, proto, dim, s) in cells})
    trows = []
    for ds, scale, proto, dim, s in keys:
        ctx = ctxs[(ds, scale, s)]
        qsets = ["all_qh"] + (["inductive_eval"] if proto == "inductive" else [])
        for A, B in contrasts:
            fa = frame_of(A, ds, scale, proto, dim, s)
            fb = frame_of(B, ds, scale, proto, dim, s)
            if fa is None or fb is None:
                continue
            for mkey, col in QH_METRICS:
                for layer in LAYERS:
                    for qset in qsets:
                        a, qa = qh_vals(fa, ctx, layer, qset, col)
                        b, qb = qh_vals(fb, ctx, layer, qset, col)
                        if a.size == 0 or qa != qb:
                            continue
                        ea, eb = bootstrap_ci(a), bootstrap_ci(b)
                        diff = paired_bootstrap_diff(a, b)
                        st, p, nnz = wilcoxon_signed_rank(a, b)
                        trows.append({"dataset": ds, "scale": scale, "protocol": proto,
                                      "dim": dim, "seed": s, "layer": layer,
                                      "query_set": qset, "metric": mkey, "A": A, "B": B,
                                      "n": ea.n, "A_mean": ea.mean, "B_mean": eb.mean,
                                      "diff_mean": diff.mean, "diff_lo": diff.lo,
                                      "diff_hi": diff.hi, "wilcoxon_stat": st,
                                      "p_value": p, "n_nonzero": nnz})
    tests = pd.DataFrame(trows)
    if len(tests):
        tests["holm_family"] = (tests["A"] + "_vs_" + tests["B"] + "|" + tests["metric"]
                                + "|" + tests["scale"] + "|" + tests["query_set"])
        tests["p_holm"] = np.nan
        tests["reject_holm"] = False
        for fam, sub in tests.groupby("holm_family"):
            h = holm_correction(sub["p_value"].fillna(1.0).to_numpy())
            tests.loc[sub.index, "p_holm"] = h["p_adjusted"]
            tests.loc[sub.index, "reject_holm"] = h["reject"]
        g = tests.groupby(["dataset", "scale", "protocol", "dim", "layer", "query_set",
                           "metric", "A", "B"])
        tests["sign_consistent_across_seeds"] = g["diff_mean"].transform(
            lambda x: bool(np.all(np.sign(x) == np.sign(x.iloc[0])) and x.iloc[0] != 0))
        tests["n_seeds"] = g["seed"].transform("nunique")
        tests = tests.sort_values(["A", "B", "metric", "dataset", "scale", "protocol",
                                   "layer", "query_set", "dim", "seed"])
        tests.to_csv(FS2 / "fullscale_capacity_tests.csv", index=False)
        print(f"wrote {len(tests)} rows -> {FS2/'fullscale_capacity_tests.csv'}")

    # ---- routed system vs the text-only index, per stratum ------------------
    # This is the T2.15 table (`fullscale_lzero_stratified.csv`) recomputed for
    # every family: the aggregate loss of the margin system at full scale is
    # concentrated in L-sub / L-part while L-zero stays positive, and the
    # aggregate hides it. Same construction here, family by family.
    srows = []
    for key, run in sorted(cells.items()):
        fam, ds, scale, proto, dim, s = key
        ctx = ctxs[(ds, scale, s)]
        a_df = pq.get(key + ("hyem_soft",))
        b_df = frame_of("text_baseline", ds, scale, proto, dim, s)
        if a_df is None or b_df is None:
            continue
        qsets = ["all_qh"] + (["inductive_eval"] if proto == "inductive" else [])
        for mkey, col in QH_METRICS:
            for layer in LAYERS:
                for qset in qsets:
                    a, qa = qh_vals(a_df, ctx, layer, qset, col)
                    b, qb = qh_vals(b_df, ctx, layer, qset, col)
                    if a.size == 0 or qa != qb:
                        continue
                    ea, eb = bootstrap_ci(a), bootstrap_ci(b)
                    diff = paired_bootstrap_diff(a, b)
                    st, p, nnz = wilcoxon_signed_rank(a, b)
                    srows.append({"family": fam, "dataset": ds, "scale": scale,
                                  "protocol": proto, "dim": dim, "seed": s,
                                  "layer": layer, "query_set": qset, "metric": mkey,
                                  "n": ea.n, "hyem_soft": ea.mean, "euclid_text": eb.mean,
                                  "diff_mean": diff.mean, "diff_lo": diff.lo,
                                  "diff_hi": diff.hi, "p_value": p, "n_nonzero": nnz})
    sysdf = pd.DataFrame(srows)
    if len(sysdf):
        sysdf["holm_family"] = (sysdf["metric"] + "|" + sysdf["scale"] + "|"
                                + sysdf["query_set"])
        sysdf["p_holm"] = np.nan
        sysdf["reject_holm"] = False
        for fam, sub in sysdf.groupby("holm_family"):
            h = holm_correction(sub["p_value"].fillna(1.0).to_numpy())
            sysdf.loc[sub.index, "p_holm"] = h["p_adjusted"]
            sysdf.loc[sub.index, "reject_holm"] = h["reject"]
        g = sysdf.groupby(["family", "dataset", "scale", "protocol", "dim", "layer",
                           "query_set", "metric"])
        sysdf["sign_consistent_across_seeds"] = g["diff_mean"].transform(
            lambda x: bool(np.all(np.sign(x) == np.sign(x.iloc[0])) and x.iloc[0] != 0))
        sysdf = sysdf.sort_values(["metric", "dataset", "scale", "protocol", "query_set",
                                   "family", "dim", "layer", "seed"])
        sysdf.to_csv(REPORTS / "fullscale_capacity_system_vs_text.csv", index=False)
        print(f"wrote {len(sysdf)} rows -> "
              f"{REPORTS/'fullscale_capacity_system_vs_text.csv'}")

    # ---- 5k -> full change, per family / protocol / dim ---------------------
    sel = aggdf[(aggdf.method == "hyem_no_gate") & (aggdf.query_set == "all_qh")]
    wide = sel.pivot_table(index=["family", "dataset", "protocol", "dim", "layer", "metric"],
                           columns="scale", values="mean")
    scale_rows = []
    for key, r in wide.iterrows():
        if not ({"5k", "full"} <= set(wide.columns)):
            break
        if pd.isna(r.get("5k")) or pd.isna(r.get("full")):
            continue
        fam, ds, proto, dim, layer, metric = key
        # per-seed deltas so the sign consistency of the collapse is visible
        per = []
        for s in (0, 1, 2):
            a = tidy[(tidy.family == fam) & (tidy.dataset == ds) & (tidy.protocol == proto)
                     & (tidy.dim == dim) & (tidy.layer == layer) & (tidy.metric == metric)
                     & (tidy.method == "hyem_no_gate") & (tidy.query_set == "all_qh")
                     & (tidy.seed == s)]
            v5 = a[a.scale == "5k"]["mean"].to_numpy()
            vf = a[a.scale == "full"]["mean"].to_numpy()
            if v5.size and vf.size:
                per.append(float(vf[0] - v5[0]))
        e = bootstrap_ci(per) if len(per) > 1 else None
        scale_rows.append({"family": fam, "dataset": ds, "protocol": proto, "dim": dim,
                           "layer": layer, "metric": metric,
                           "mean_5k": float(r["5k"]), "mean_full": float(r["full"]),
                           "delta": float(r["full"] - r["5k"]),
                           "ratio": float(r["full"] / r["5k"]) if r["5k"] else np.nan,
                           "n_seeds": len(per),
                           "delta_seed_lo": e.lo if e else np.nan,
                           "delta_seed_hi": e.hi if e else np.nan,
                           "sign_consistent": bool(len(per) > 1 and
                                                   np.all(np.sign(per) == np.sign(per[0])))})
    scaledf = pd.DataFrame(scale_rows).sort_values(
        ["metric", "dataset", "protocol", "layer", "family", "dim"])
    scaledf.to_csv(REPORTS / "fullscale_capacity_scale.csv", index=False)
    print(f"wrote {len(scaledf)} rows -> {REPORTS/'fullscale_capacity_scale.csv'}")

    # ---- the crossover table -----------------------------------------------
    if len(tests):
        cx = tests[(tests.A == "margin_lorentz") & (tests.B == "margin_euclid")
                   & (tests.layer == "all") & (tests.query_set == "all_qh")].copy()
        cx.to_csv(FS2 / "fullscale_capacity_crossover.csv", index=False)
        print(f"wrote {len(cx)} rows -> {FS2/'fullscale_capacity_crossover.csv'}")

    # ---- console: the capacity curve ---------------------------------------
    show = aggdf[(aggdf.method == "hyem_no_gate") & (aggdf.layer == "all")
                 & (aggdf.metric == "QH_parent_hits10") & (aggdf.query_set == "all_qh")]
    for (ds, scale, proto), g in show.groupby(["dataset", "scale", "protocol"]):
        print(f"\n== {ds} / {scale} / {proto} -- Q-H Parent Hits@10 "
              f"(structural branch, ALL) ==")
        print(g.pivot_table(index="family", columns="dim", values="mean")
              .to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
