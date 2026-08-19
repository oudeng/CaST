#!/usr/bin/env python
"""T2.25 / risk L-12 -- is the L-zero claim an artefact of the stopword list?

Phase 2's single surviving positive claim is stratified: the pure structural
branch beats a plain text index on L-zero (queries sharing no content token
with any gold parent) and loses everywhere else. "Content token" is defined by
`hyem.eval.stratify.STOPWORDS`, which was hand-written for HPO -- it strips
`abnormal / abnormality / abnormalities` and nothing analogous for DO or GO.
A reviewer can therefore ask whether the stratum carrying the only positive
result is an artefact of the authors' word list.

This script re-runs the headline contrast under a rule that contains no
ontology-specific author judgement: generic function words plus every token
occurring in more than `threshold` of *that ontology's own* node labels. The
threshold is swept (0.5 / 1 / 2 / 5 %) so the conclusion cannot rest on one
tuned value. `adaptive_legacy` (the T2.24 variant, which keeps the HPO
scaffolding words on top) is included for continuity.

Pure CPU re-analysis: the ranked results on disk do not change, only which
query falls in which stratum.

Reads (never writes): data_R1/fullscale (HPO, DO), data_R1/go (GO).
Writes: reports/phase2/stratification_robustness.csv
        reports/phase2/_t225_dropped_tokens.csv
        data_R1/strat2/layer_assignments_<ds>_s<seed>.csv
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
from hyem.eval.stratify import (adaptive_stopwords, load_run, make_stopwords,
                                stratify_queries)
from hyem.io import read_jsonl

# dataset -> (run tree, cell-name pattern, subset size used by the builder)
TREES = {
    "hpo": ("data_R1/fullscale",
            re.compile(r"^hpo_(lorentz|euclidean)_(full|inductive|edge_holdout)_d(\d+)_s(\d+)$"),
            20000),
    "do": ("data_R1/fullscale",
           re.compile(r"^do_(lorentz|euclidean)_(full|inductive|edge_holdout)_d(\d+)_s(\d+)$"),
           20000),
    "go": ("data_R1/go",
           re.compile(r"^go_(lorentz|euclidean)_(full|inductive|edge_holdout)_d(\d+)_s(\d+)$"),
           60000),
}

# the headline cell: full scale, d=256, inductive protocol, both geometries
PROTOCOL = "inductive"
DIM = 256
GEOMETRIES = ["lorentz", "euclidean"]
METHODS = ["hyem_no_gate", "hyem_soft", "euclid_text"]
CONTRASTS = [("hyem_no_gate", "euclid_text"), ("hyem_soft", "euclid_text")]
LAYERS = ["all", "L-sub", "L-part", "L-zero"]
METRICS = {"QH_parent_hits10": "hits10", "QH_parent_mrr": "rr"}
QSETS = ["all_qh", "inductive_eval"]

# (rule, threshold). `default` = today's behaviour; the sweep is the point.
RULES = [("default", None),
         ("adaptive", 0.005), ("adaptive", 0.01),
         ("adaptive", 0.02), ("adaptive", 0.05),
         ("adaptive_legacy", 0.02)]


def rule_id(rule: str, thr) -> str:
    return rule if thr is None else f"{rule}@{thr:g}"


# --------------------------------------------------------------------------- #
# per (dataset, seed) context: queries, answerability, layer maps per rule
# --------------------------------------------------------------------------- #
def run_context(run: Path, rules) -> dict:
    meta = load_run(run)
    id2name = meta["id2name"]
    queries = read_jsonl(run / "queries_test.jsonl")
    qids = [l.strip() for l in open(run / "query_ids_test.txt", encoding="utf-8") if l.strip()]
    for q, qid in zip(queries, qids):
        q["qid"] = qid

    splits = json.loads((run / "splits.json").read_text(encoding="utf-8"))
    test_nodes = set(splits["test"])
    qh = [q for q in queries if q["type"] == "QH"]
    answerable = {q["qid"] for q in qh
                  if any(p not in test_nodes for p in q.get("pos_ids", []))}

    labels = list(id2name.values())
    layer_of, stop_info = {}, {}
    for rule, thr in rules:
        rid = rule_id(rule, thr)
        sw = make_stopwords(rule, labels=labels,
                            threshold=thr if thr is not None else 0.02)
        st = stratify_queries(queries, id2name, "QH", stopwords=sw)
        layer_of[rid] = {qid: s.layer for qid, s in st.items()}
        adapt = set() if rule == "default" else adaptive_stopwords(labels, thr)
        stop_info[rid] = {"n_stopwords": len(sw), "n_adaptive": len(adapt),
                          "adaptive_tokens": sorted(adapt)}
    return {"layer_of": layer_of, "stop_info": stop_info, "answerable": answerable,
            "n_qh": len(qh), "n_labels": len(labels)}


def collect(repo: Path, datasets, rules, seeds):
    """-> (CTX, PQ). PQ[(ds, geom, seed, method)] = per-query df indexed by qid."""
    CTX, PQ = {}, {}
    for ds in datasets:
        root_rel, pat, subset = TREES[ds]
        root = repo / root_rel
        if not root.exists():
            print(f"[warn] {root} missing; skipping {ds}")
            continue
        for cdir in sorted(p for p in root.iterdir() if p.is_dir() and pat.match(p.name)):
            geom, proto, dim, seed = pat.match(cdir.name).groups()
            dim, seed = int(dim), int(seed)
            if proto != PROTOCOL or dim != DIM or seed not in seeds:
                continue
            run = cdir / ds / f"{subset}_seed{seed}"
            if not (run / "queries_test.jsonl").exists():
                print(f"[warn] {run} incomplete")
                continue
            if (ds, seed) not in CTX:
                CTX[(ds, seed)] = run_context(run, rules)
                print(f"[ctx ] {ds} s{seed}: {CTX[(ds, seed)]['n_qh']} Q-H, "
                      f"{CTX[(ds, seed)]['n_labels']} labels")
            for method in METHODS:
                f = run / "results" / f"per_query_{method}.csv"
                if not f.exists():
                    print(f"[warn] missing {f}")
                    continue
                df = pd.read_csv(f)
                PQ[(ds, geom, seed, method)] = df[df["type"] == "QH"].set_index("qid")
            print(f"[load] {cdir.name}")
    return CTX, PQ


def select(CTX, PQ, ds, geom, seed, method, rid, layer, qset, col):
    d = PQ.get((ds, geom, seed, method))
    if d is None:
        return None, None
    c = CTX[(ds, seed)]
    idx = list(d.index)
    if qset == "inductive_eval":
        idx = [q for q in idx if q in c["answerable"]]
    lay = c["layer_of"][rid]
    idx = [q for q in idx if q in lay]          # stratified queries only
    if layer != "all":
        idx = [q for q in idx if lay[q] == layer]
    return idx, d


def paired_vectors(CTX, PQ, ds, geom, seed_group, a, b, rid, layer, qset, col):
    va, vb = [], []
    for s in seed_group:
        A, B = PQ.get((ds, geom, s, a)), PQ.get((ds, geom, s, b))
        if A is None or B is None:
            continue
        idx, _ = select(CTX, PQ, ds, geom, s, a, rid, layer, qset, col)
        idx = [q for q in idx if q in B.index]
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
    ap.add_argument("--strat_dir", default="CAST_ROOT/code_HyEm/data_R1/strat2")
    ap.add_argument("--datasets", nargs="+", default=["hpo", "do", "go"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = ap.parse_args()
    repo, out = Path(args.repo), Path(args.out_dir)
    strat = Path(args.strat_dir)
    out.mkdir(parents=True, exist_ok=True)
    strat.mkdir(parents=True, exist_ok=True)

    CTX, PQ = collect(repo, args.datasets, RULES, set(args.seeds))
    if not CTX:
        print("[fatal] nothing loaded")
        return

    rids = [rule_id(r, t) for r, t in RULES]
    seed_groups = [([s], str(s)) for s in sorted(args.seeds)] + [(sorted(args.seeds), "pooled")]

    # ------------------------------------------------------------------ #
    # 0. the stopword sets themselves, and the per-query layer assignments
    # ------------------------------------------------------------------ #
    tok_rows = []
    for (ds, seed), c in sorted(CTX.items()):
        for (rule, thr) in RULES:
            rid = rule_id(rule, thr)
            info = c["stop_info"][rid]
            tok_rows.append({"ontology": ds, "seed": seed, "rule": rule,
                             "threshold": thr, "rule_id": rid,
                             "n_labels": c["n_labels"],
                             "n_stopwords_total": info["n_stopwords"],
                             "n_adaptive_tokens": info["n_adaptive"],
                             "adaptive_tokens": ";".join(info["adaptive_tokens"])})
        rows = []
        for rid in rids:
            for qid, lay in c["layer_of"][rid].items():
                rows.append({"qid": qid, "rule_id": rid, "layer": lay})
        pd.DataFrame(rows).to_csv(strat / f"layer_assignments_{ds}_s{seed}.csv", index=False)
    pd.DataFrame(tok_rows).to_csv(out / "_t225_dropped_tokens.csv", index=False)
    print(f"[write] _t225_dropped_tokens.csv  {len(tok_rows)} rows")

    rows = []

    # ------------------------------------------------------------------ #
    # 1. stratum composition (share of Q-H test queries per layer)
    # ------------------------------------------------------------------ #
    for ds in args.datasets:
        for (rule, thr) in RULES:
            rid = rule_id(rule, thr)
            for grp, gname in seed_groups:
                lays = []
                for s in grp:
                    c = CTX.get((ds, s))
                    if c is None:
                        continue
                    lays += list(c["layer_of"][rid].values())
                if not lays:
                    continue
                cnt = Counter(lays)
                n_tot = len(lays)
                for lay in ["L-sub", "L-part", "L-zero"]:
                    ind = np.array([1.0 if v == lay else 0.0 for v in lays])
                    e = bootstrap_ci(ind)
                    rows.append({"section": "share", "rule": rule, "threshold": thr,
                                 "rule_id": rid, "ontology": ds, "geometry": "",
                                 "seed": gname, "layer": lay, "query_set": "all_qh",
                                 "metric": "stratum_share", "method": "",
                                 "n": n_tot, "n_layer": cnt[lay],
                                 "share": cnt[lay] / n_tot,
                                 "mean": cnt[lay] / n_tot, "lo": e.lo, "hi": e.hi})

    # ------------------------------------------------------------------ #
    # 2. per-method means with bootstrap CIs
    # ------------------------------------------------------------------ #
    for ds in args.datasets:
        for geom in GEOMETRIES:
            for (rule, thr) in RULES:
                rid = rule_id(rule, thr)
                for grp, gname in seed_groups:
                    for layer in ["all", "L-zero"]:
                        for qset in QSETS:
                            for mname, col in METRICS.items():
                                for method in METHODS:
                                    vv, ntot = [], 0
                                    for s in grp:
                                        if (ds, geom, s, method) not in PQ:
                                            continue
                                        idx, d = select(CTX, PQ, ds, geom, s, method,
                                                        rid, layer, qset, col)
                                        if idx:
                                            vv.append(d.loc[idx, col].values)
                                        ntot += len(CTX[(ds, s)]["layer_of"][rid])
                                    if not vv:
                                        continue
                                    v = np.concatenate(vv)
                                    e = bootstrap_ci(v)
                                    rows.append({"section": "method", "rule": rule,
                                                 "threshold": thr, "rule_id": rid,
                                                 "ontology": ds, "geometry": geom,
                                                 "seed": gname, "layer": layer,
                                                 "query_set": qset, "metric": mname,
                                                 "method": method, "n": e.n,
                                                 "n_layer": e.n,
                                                 "share": e.n / max(1, ntot),
                                                 "mean": e.mean, "lo": e.lo, "hi": e.hi})

    # ------------------------------------------------------------------ #
    # 3. the headline contrasts
    # ------------------------------------------------------------------ #
    for ds in args.datasets:
        for geom in GEOMETRIES:
            for (rule, thr) in RULES:
                rid = rule_id(rule, thr)
                for grp, gname in seed_groups:
                    for layer in LAYERS:
                        for qset in QSETS:
                            for mname, col in METRICS.items():
                                for a, b in CONTRASTS:
                                    va, vb = paired_vectors(CTX, PQ, ds, geom, grp,
                                                            a, b, rid, layer, qset, col)
                                    if va is None or len(va) < 2:
                                        continue
                                    dd = paired_bootstrap_diff(va, vb)
                                    stat, p, nz = wilcoxon_signed_rank(va, vb)
                                    rows.append({
                                        "section": "contrast", "rule": rule,
                                        "threshold": thr, "rule_id": rid,
                                        "ontology": ds, "geometry": geom, "seed": gname,
                                        "layer": layer, "query_set": qset,
                                        "metric": mname, "method": f"{a}-{b}",
                                        "n": len(va), "n_layer": len(va),
                                        "share": np.nan,
                                        "mean": dd.mean, "lo": dd.lo, "hi": dd.hi,
                                        "mean_a": float(va.mean()),
                                        "mean_b": float(vb.mean()),
                                        "p_value": p, "wilcoxon_stat": stat,
                                        "n_nonzero": nz})

    df = pd.DataFrame(rows)

    # ---- Holm inside (rule_id, metric, query_set, layer, seed): the family is
    # the 3 ontologies x 2 geometries x 2 contrasts reported side by side.
    df["p_holm"] = np.nan
    df["reject_holm"] = False
    m = df["section"] == "contrast"
    for _, g in df[m].groupby(["rule_id", "metric", "query_set", "layer", "seed"]):
        h = holm_correction(g["p_value"].values)
        df.loc[g.index, "p_holm"] = h["p_adjusted"]
        df.loc[g.index, "reject_holm"] = h["reject"]

    cols = ["section", "rule", "threshold", "rule_id", "ontology", "geometry", "seed",
            "layer", "query_set", "metric", "method", "n", "n_layer", "share",
            "mean", "lo", "hi", "mean_a", "mean_b", "p_value", "p_holm",
            "reject_holm", "wilcoxon_stat", "n_nonzero"]
    df = df.reindex(columns=cols)
    df.to_csv(out / "stratification_robustness.csv", index=False)
    print(f"[write] stratification_robustness.csv  {len(df)} rows")

    # ---- console summary: L-zero share + headline margin per rule ----------
    sh = (df[(df.section == "share") & (df.layer == "L-zero") & (df.seed == "pooled")]
          .pivot_table(index="rule_id", columns="ontology", values="share"))
    print("\n== L-zero share (pooled over seeds) ==")
    print(sh.to_string(float_format=lambda v: f"{v:.4f}"))

    hl = df[(df.section == "contrast") & (df.layer == "L-zero") & (df.seed == "pooled")
            & (df.metric == "QH_parent_hits10") & (df.query_set == "all_qh")]
    print("\n== L-zero margin, d=256 inductive, all_qh, pooled ==")
    for (a, b) in CONTRASTS:
        sub = hl[hl.method == f"{a}-{b}"]
        piv = sub.pivot_table(index="rule_id", columns=["ontology", "geometry"], values="mean")
        print(f"\n-- {a} - {b}")
        print(piv.to_string(float_format=lambda v: f"{v:+.4f}"))


if __name__ == "__main__":
    main()
