#!/usr/bin/env python
"""T2.5.4 -- full-ontology evidence at 5 seeds, with the two seed sources split.

WHAT THIS ANSWERS
-----------------
Phase 2's single surviving positive claim is stratified: the pure structural
branch beats a plain text index on the L-zero stratum. On HPO the L-zero margin
is positive in every cell but never survives Holm at n~500 per seed, which looks
like a power problem. T2.5.4 tops the evidence up from 3 to 5 seeds and asks
whether it becomes significant. If it does not, that is what gets reported.

SEEDS. Two seeds do different things and are varied separately (the T2.14
design, so the variance components are comparable with Phase 2's):
  subset_seed  seeds 01_build_subset.py -> splits, held-out edges, query sets.
               (At full ontology scale the BFS exhausts the graph, so the NODE
               SET is seed-invariant; what moves is the split and the queries.)
  train_seed   seeds init / negative sampling / shuffling in 04, 05, 06 only.
  diagonal (s,s) s=0..4   the 5 seeds of the headline (both sources move)
  subset arm (s,0)        train arm (0,t)   -> std_subset, std_train, share

SYSTEMS (the task's method names -> what is on disk):
  margin_lorentz  geometry=lorentz   run, results/per_query_hyem_no_gate.csv
  margin_euclid   geometry=euclidean run, results/per_query_hyem_no_gate.csv
  euclid_text     the text index; identical in both geometry runs (same
                  emb_nodes, same index_text, same allowed-node set), which the
                  `device_check` section verifies rather than assumes.

STATISTICS. Significance comes from PER-QUERY paired tests computed WITHIN each
seed (n = 300-1100 Q-H queries, real power), Holm-corrected over the family
reported side by side. A seed-level Wilcoxon over 5 seeds cannot go below
2/2^5 = 0.0625, so those rows are emitted for completeness only and every one
carries `underpowered_by_construction`. Rows that pool per-query vectors ACROSS
seeds carry `pooled_queries_across_seeds`: the subsets overlap heavily
(Jaccard 0.65-0.86 at 5k), so such a p-value is anticonservative and is never
the basis of a claim.

STRATIFICATION. Pre-registered adaptive rule, theta = 2% (decision D12), passed
explicitly via `stopwords=`; the historical `default` rule is computed alongside
for the supplement.

Reads (never writes): data_R1/seeds5, and data_R1/{fullscale,go} for the
device-reproducibility check only.
Writes: reports/phase2_5/seeds5_topup.csv
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hyem.eval.stats import (bootstrap_ci, holm_correction, paired_bootstrap_diff,
                             wilcoxon_signed_rank)
from hyem.eval.stratify import load_run, make_stopwords, stratify_queries
from hyem.io import read_jsonl

CELL = re.compile(r"^(hpo|do|go)_n(\d+)_(lorentz|euclidean)_(full|inductive|edge_holdout)"
                  r"_d(\d+)_s(\d+)t(\d+)$")
SUBSET_OF = {"hpo": 20000, "do": 20000, "go": 60000}

DIM = 256
PROTOCOLS = ["inductive", "full"]
LAYERS = ["all", "L-sub", "L-part", "L-zero"]
METRICS = {"QH_parent_hits10": "hits10", "QH_parent_mrr": "rr"}
QSETS = ["all_qh", "inductive_eval"]
RULES = [("adaptive", 0.02), ("default", None)]

# system -> (geometry, per_query file stem)
SYSTEMS = {"margin_lorentz": ("lorentz", "hyem_no_gate"),
           "margin_euclid": ("euclidean", "hyem_no_gate"),
           "euclid_text": ("lorentz", "euclid_text")}
CONTRASTS = [("margin_lorentz", "euclid_text"),
             ("margin_euclid", "euclid_text"),
             ("margin_lorentz", "margin_euclid")]

DIAGONAL = [(s, s) for s in range(5)]
SUBSET_ARM = [(s, 0) for s in range(5)]
TRAIN_ARM = [(0, t) for t in range(5)]


def rule_id(rule, thr):
    return rule if thr is None else f"{rule}@{thr:g}"


RIDS = [rule_id(r, t) for r, t in RULES]
PRIMARY_RID = rule_id("adaptive", 0.02)


# --------------------------------------------------------------------------- #
# contexts: layer assignment depends on the SUBSET seed only
# --------------------------------------------------------------------------- #
def run_context(run: Path) -> dict:
    meta = load_run(run)
    id2name = meta["id2name"]
    queries = read_jsonl(run / "queries_test.jsonl")
    qids = [l.strip() for l in open(run / "query_ids_test.txt", encoding="utf-8") if l.strip()]
    for q, qid in zip(queries, qids):
        q["qid"] = qid

    splits = json.loads((run / "splits.json").read_text(encoding="utf-8"))
    test_nodes = set(splits["test"])
    qh = [q for q in queries if q["type"] == "QH"]
    # `inductive_eval`: queries with at least one gold parent that is NOT a test
    # node, i.e. answerable at all when the index is restricted to train nodes.
    answerable = {q["qid"] for q in qh
                  if any(p not in test_nodes for p in q.get("pos_ids", []))}

    labels = list(id2name.values())
    layer_of = {}
    for rule, thr in RULES:
        sw = make_stopwords(rule, labels=labels, threshold=thr if thr is not None else 0.02)
        st = stratify_queries(queries, id2name, "QH", stopwords=sw)
        layer_of[rule_id(rule, thr)] = {qid: s.layer for qid, s in st.items()}
    return {"layer_of": layer_of, "answerable": answerable, "n_qh": len(qh)}


def load_cells(root: Path, ds_list, protocols, dim):
    """-> PQ[(ds, proto, sseed, tseed, system)] = per-query QH frame indexed by qid."""
    PQ, seen = {}, {}
    if not root.exists():
        return PQ, seen
    for cdir in sorted(p for p in root.iterdir() if p.is_dir() and CELL.match(p.name)):
        ds, sub, geom, proto, d, ss, ts = CELL.match(cdir.name).groups()
        sub, d, ss, ts = int(sub), int(d), int(ss), int(ts)
        if ds not in ds_list or proto not in protocols or d != dim or sub != SUBSET_OF[ds]:
            continue
        run = cdir / ds / f"{SUBSET_OF[ds]}_seed{ss}"
        if not (run / "results" / "summary.csv").exists():
            print(f"[warn] incomplete {cdir.name}")
            continue
        seen[(ds, ss)] = run
        for sysname, (g, stem) in SYSTEMS.items():
            if g != geom:
                continue
            f = run / "results" / f"per_query_{stem}.csv"
            if not f.exists():
                print(f"[warn] missing {f}")
                continue
            df = pd.read_csv(f)
            PQ[(ds, proto, ss, ts, sysname)] = df[df["type"] == "QH"].set_index("qid")
        # the euclidean run's own text copy, kept only for the identity check
        if geom == "euclidean":
            f = run / "results" / "per_query_euclid_text.csv"
            if f.exists():
                df = pd.read_csv(f)
                PQ[(ds, proto, ss, ts, "euclid_text_from_euclidean_run")] = \
                    df[df["type"] == "QH"].set_index("qid")
    return PQ, seen


def sel_index(ctx, frame, rid, layer, qset):
    idx = list(frame.index)
    if qset == "inductive_eval":
        idx = [q for q in idx if q in ctx["answerable"]]
    lay = ctx["layer_of"][rid]
    idx = [q for q in idx if q in lay]
    if layer != "all":
        idx = [q for q in idx if lay[q] == layer]
    return idx


def paired(ctx_of, PQ, ds, proto, cfgs, a, b, rid, layer, qset, col):
    """Concatenated paired vectors over the given seed configurations."""
    va, vb = [], []
    for ss, ts in cfgs:
        A, B = PQ.get((ds, proto, ss, ts, a)), PQ.get((ds, proto, ss, ts, b))
        if A is None or B is None:
            continue
        idx = sel_index(ctx_of[(ds, ss)], A, rid, layer, qset)
        idx = [q for q in idx if q in B.index]
        if not idx:
            continue
        va.append(A.loc[idx, col].values)
        vb.append(B.loc[idx, col].values)
    if not va:
        return None, None
    return np.concatenate(va), np.concatenate(vb)


def var_share(std_a, std_b):
    va, vb = std_a ** 2, std_b ** 2
    return float(va / (va + vb)) if (va + vb) > 0 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="CAST_ROOT/code_HyEm")
    ap.add_argument("--root", default="data_R1/seeds5")
    ap.add_argument("--out", default="CAST_ROOT/reports/phase2_5/seeds5_topup.csv")
    ap.add_argument("--datasets", nargs="+", default=["hpo", "do", "go"])
    args = ap.parse_args()
    repo = Path(args.repo)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    PQ, runs = load_cells(repo / args.root, set(args.datasets), PROTOCOLS, DIM)
    if not PQ:
        print("[fatal] no cells loaded")
        return
    ctx_of = {}
    for (ds, ss), run in sorted(runs.items()):
        ctx_of[(ds, ss)] = run_context(run)
        print(f"[ctx ] {ds} subset_seed={ss}: {ctx_of[(ds, ss)]['n_qh']} Q-H queries")

    have = sorted({(ds, p, s, t) for (ds, p, s, t, _) in PQ})
    print(f"[load] {len(have)} (dataset, protocol, sseed, tseed) cells")

    rows = []

    def add(**kw):
        rows.append(kw)

    # ------------------------------------------------------------------ #
    # 0. stratum composition under each rule
    # ------------------------------------------------------------------ #
    for (ds, ss), c in sorted(ctx_of.items()):
        for rid in RIDS:
            lays = list(c["layer_of"][rid].values())
            for lay in ["L-sub", "L-part", "L-zero"]:
                ind = np.array([1.0 if v == lay else 0.0 for v in lays])
                e = bootstrap_ci(ind)
                add(section="share", rule_id=rid, ontology=ds, protocol="", dim=DIM,
                    subset_seed=ss, train_seed=np.nan, seed_arm="subset_seed_only",
                    seed_group=f"s{ss}", system="", layer=lay, query_set="all_qh",
                    metric="stratum_share", n=len(lays), mean=float(ind.mean()),
                    lo=e.lo, hi=e.hi)

    # ------------------------------------------------------------------ #
    # 1. per-cell levels (bootstrap CI over queries)
    # ------------------------------------------------------------------ #
    for (ds, proto, ss, ts, sysname), frame in sorted(PQ.items()):
        if sysname.endswith("_from_euclidean_run"):
            continue
        c = ctx_of[(ds, ss)]
        for rid, layer, qset, (mname, col) in product(RIDS, LAYERS, QSETS, METRICS.items()):
            idx = sel_index(c, frame, rid, layer, qset)
            if len(idx) < 2:
                continue
            e = bootstrap_ci(frame.loc[idx, col].values)
            add(section="level", rule_id=rid, ontology=ds, protocol=proto, dim=DIM,
                subset_seed=ss, train_seed=ts,
                seed_arm=arm_of(ss, ts), seed_group=f"s{ss}t{ts}",
                system=sysname, layer=layer, query_set=qset, metric=mname,
                n=e.n, mean=e.mean, lo=e.lo, hi=e.hi)

    # ------------------------------------------------------------------ #
    # 2. per-cell paired contrasts (the load-bearing tests)
    # ------------------------------------------------------------------ #
    for (ds, proto, ss, ts) in have:
        c = ctx_of[(ds, ss)]
        for (a, b), rid, layer, qset, (mname, col) in product(
                CONTRASTS, RIDS, LAYERS, QSETS, METRICS.items()):
            va, vb = paired(ctx_of, PQ, ds, proto, [(ss, ts)], a, b, rid, layer, qset, col)
            if va is None or va.size < 2:
                continue
            dd = paired_bootstrap_diff(va, vb)
            stat, p, nz = wilcoxon_signed_rank(va, vb)
            add(section="contrast", rule_id=rid, ontology=ds, protocol=proto, dim=DIM,
                subset_seed=ss, train_seed=ts,
                seed_arm=arm_of(ss, ts), seed_group=f"s{ss}t{ts}",
                system=f"{a}-{b}", layer=layer, query_set=qset, metric=mname,
                n=int(va.size), mean=dd.mean, lo=dd.lo, hi=dd.hi,
                mean_a=float(va.mean()), mean_b=float(vb.mean()),
                p_value=p, wilcoxon_stat=stat, n_nonzero=nz,
                test_unit="query", pooled_queries_across_seeds=False)

    # ------------------------------------------------------------------ #
    # 3. seed-group aggregates: mean over seeds of the per-seed effect, with a
    #    bootstrap CI over SEEDS, plus the query-pooled reading (flagged).
    # ------------------------------------------------------------------ #
    GROUPS = [("diagonal5", DIAGONAL), ("subset_arm", SUBSET_ARM), ("train_arm", TRAIN_ARM)]
    for gname, cfgs in GROUPS:
        for ds, proto in product(args.datasets, PROTOCOLS):
            avail = [(s, t) for (s, t) in cfgs if (ds, proto, s, t) in
                     {(d, p, ss, ts) for (d, p, ss, ts) in have}]
            if len(avail) < 2:
                continue
            for (a, b), rid, layer, qset, (mname, col) in product(
                    CONTRASTS, RIDS, LAYERS, QSETS, METRICS.items()):
                per_seed = []
                for cfg in avail:
                    va, vb = paired(ctx_of, PQ, ds, proto, [cfg], a, b, rid, layer, qset, col)
                    if va is None or va.size < 2:
                        continue
                    per_seed.append(float((va - vb).mean()))
                if len(per_seed) < 2:
                    continue
                arr = np.array(per_seed)
                e = bootstrap_ci(arr)          # CI over seeds, not over queries
                stat, p, nz = wilcoxon_signed_rank(arr, np.zeros_like(arr))
                add(section="seed_agg", rule_id=rid, ontology=ds, protocol=proto, dim=DIM,
                    subset_seed=np.nan, train_seed=np.nan, seed_arm=gname,
                    seed_group=gname, system=f"{a}-{b}", layer=layer,
                    query_set=qset, metric=mname, n=len(arr), mean=float(arr.mean()),
                    lo=e.lo, hi=e.hi, std=float(arr.std(ddof=1)),
                    n_positive=int((arr > 0).sum()), spread=float(arr.max() - arr.min()),
                    p_value=p, wilcoxon_stat=stat, n_nonzero=nz,
                    test_unit="seed", wilcoxon_p_floor=2.0 / 2 ** len(arr),
                    underpowered_by_construction=True,
                    per_seed_values=";".join(f"{v:.6f}" for v in arr))

                # query-pooled reading (anticonservative, flagged, never a claim)
                va, vb = paired(ctx_of, PQ, ds, proto, avail, a, b, rid, layer, qset, col)
                if va is not None and va.size >= 2:
                    dd = paired_bootstrap_diff(va, vb)
                    stat, p, nz = wilcoxon_signed_rank(va, vb)
                    add(section="contrast_pooled", rule_id=rid, ontology=ds, protocol=proto,
                        dim=DIM, subset_seed=np.nan, train_seed=np.nan, seed_arm=gname,
                        seed_group=f"{gname}_pooled", system=f"{a}-{b}", layer=layer,
                        query_set=qset, metric=mname, n=int(va.size), mean=dd.mean,
                        lo=dd.lo, hi=dd.hi, mean_a=float(va.mean()), mean_b=float(vb.mean()),
                        p_value=p, wilcoxon_stat=stat, n_nonzero=nz, test_unit="query",
                        pooled_queries_across_seeds=True)

    # ------------------------------------------------------------------ #
    # 4. variance decomposition: subset arm vs train arm
    # ------------------------------------------------------------------ #
    for ds, proto in product(args.datasets, PROTOCOLS):
        for (a, b), rid, layer, qset, (mname, col) in product(
                CONTRASTS, RIDS, LAYERS, QSETS, METRICS.items()):
            comp = {}
            for gname, cfgs in GROUPS:
                vals = []
                for cfg in cfgs:
                    va, vb = paired(ctx_of, PQ, ds, proto, [cfg], a, b, rid, layer, qset, col)
                    if va is None or va.size < 2:
                        continue
                    vals.append(float((va - vb).mean()))
                if len(vals) >= 2:
                    comp[gname] = np.array(vals)
            if "subset_arm" not in comp or "train_arm" not in comp:
                continue
            ss_, ts_ = comp["subset_arm"].std(ddof=1), comp["train_arm"].std(ddof=1)
            add(section="variance", rule_id=rid, ontology=ds, protocol=proto, dim=DIM,
                subset_seed=np.nan, train_seed=np.nan, seed_arm="decomposition",
                seed_group="arms", system=f"{a}-{b}", layer=layer, query_set=qset,
                metric=mname, n=len(comp["subset_arm"]) + len(comp["train_arm"]),
                mean=float(np.mean(np.concatenate([comp["subset_arm"], comp["train_arm"]]))),
                std_subset_seed=float(ss_), std_train_seed=float(ts_),
                subset_variance_share=var_share(ss_, ts_),
                std_diagonal=float(comp["diagonal5"].std(ddof=1)) if "diagonal5" in comp else np.nan,
                n_subset=len(comp["subset_arm"]), n_train=len(comp["train_arm"]))

    # also decompose the LEVELS (so a collapse shows up as level variance)
    for ds, proto, sysname in product(args.datasets, PROTOCOLS,
                                      ["margin_lorentz", "margin_euclid", "euclid_text"]):
        for rid, layer, qset, (mname, col) in product(RIDS, LAYERS, QSETS, METRICS.items()):
            comp = {}
            for gname, cfgs in GROUPS:
                vals = []
                for (s, t) in cfgs:
                    fr = PQ.get((ds, proto, s, t, sysname))
                    if fr is None:
                        continue
                    idx = sel_index(ctx_of[(ds, s)], fr, rid, layer, qset)
                    if len(idx) < 2:
                        continue
                    vals.append(float(fr.loc[idx, col].mean()))
                if len(vals) >= 2:
                    comp[gname] = np.array(vals)
            if "subset_arm" not in comp or "train_arm" not in comp:
                continue
            ss_, ts_ = comp["subset_arm"].std(ddof=1), comp["train_arm"].std(ddof=1)
            add(section="variance_level", rule_id=rid, ontology=ds, protocol=proto, dim=DIM,
                subset_seed=np.nan, train_seed=np.nan, seed_arm="decomposition",
                seed_group="arms", system=sysname, layer=layer, query_set=qset, metric=mname,
                n=len(comp["subset_arm"]) + len(comp["train_arm"]),
                mean=float(np.mean(np.concatenate([comp["subset_arm"], comp["train_arm"]]))),
                std_subset_seed=float(ss_), std_train_seed=float(ts_),
                subset_variance_share=var_share(ss_, ts_),
                std_diagonal=float(comp["diagonal5"].std(ddof=1)) if "diagonal5" in comp else np.nan,
                n_subset=len(comp["subset_arm"]), n_train=len(comp["train_arm"]))

    # ------------------------------------------------------------------ #
    # 5. the DO-5k adapter/Lorentz collapse: does it recur at full scale?
    #    Flag = the lorentz structural branch falling far below its equal-capacity
    #    euclidean twin in the SAME cell (the 5k event was 0.119 vs 0.458).
    # ------------------------------------------------------------------ #
    for (ds, proto, ss, ts) in have:
        L = PQ.get((ds, proto, ss, ts, "margin_lorentz"))
        E = PQ.get((ds, proto, ss, ts, "margin_euclid"))
        if L is None or E is None:
            continue
        c = ctx_of[(ds, ss)]
        iL = sel_index(c, L, PRIMARY_RID, "all", "all_qh")
        iE = sel_index(c, E, PRIMARY_RID, "all", "all_qh")
        if len(iL) < 2 or len(iE) < 2:
            continue
        mL, mE = float(L.loc[iL, "hits10"].mean()), float(E.loc[iE, "hits10"].mean())
        ratio = mL / mE if mE > 0 else np.nan
        add(section="collapse_check", rule_id=PRIMARY_RID, ontology=ds, protocol=proto,
            dim=DIM, subset_seed=ss, train_seed=ts, seed_arm=arm_of(ss, ts),
            seed_group=f"s{ss}t{ts}", system="margin_lorentz/margin_euclid", layer="all",
            query_set="all_qh", metric="QH_parent_hits10", n=len(iL), mean=ratio,
            mean_a=mL, mean_b=mE,
            collapse_flag=bool(ratio < 0.6), collapse_threshold=0.6)

    # ------------------------------------------------------------------ #
    # 6. device reproducibility: the CPU re-run of s0t0/s1t1/s2t2 against the
    #    GPU originals of T2.15 / T2.24. Same seeds, same code, different device.
    # ------------------------------------------------------------------ #
    # The legacy trees keep T2.15/T2.24's original naming (no n${subset} field).
    LEGACY = {"hpo": ("data_R1/fullscale", "hpo_{g}_{p}_d256_s{s}"),
              "do": ("data_R1/fullscale", "do_{g}_{p}_d256_s{s}"),
              "go": ("data_R1/go", "go_{g}_{p}_d256_s{s}")}
    for ds, proto, s in product(args.datasets, PROTOCOLS, [0, 1, 2]):
        tree, pat = LEGACY[ds]
        for sysname, (geom, stem) in SYSTEMS.items():
            old = (repo / tree / pat.format(g=geom, p=proto, s=s) / ds /
                   f"{SUBSET_OF[ds]}_seed{s}" / "results" / f"per_query_{stem}.csv")
            new = PQ.get((ds, proto, s, s, sysname))
            if not old.exists() or new is None:
                continue
            o = pd.read_csv(old)
            o = o[o["type"] == "QH"].set_index("qid")
            idx = [q for q in new.index if q in o.index]
            if len(idx) < 2:
                continue
            for mname, col in METRICS.items():
                d = new.loc[idx, col].values - o.loc[idx, col].values
                add(section="device_check", rule_id=PRIMARY_RID, ontology=ds, protocol=proto,
                    dim=DIM, subset_seed=s, train_seed=s, seed_arm="diagonal",
                    seed_group=f"s{s}t{s}", system=f"{sysname}_cpu_minus_gpu", layer="all",
                    query_set="all_qh", metric=mname, n=len(idx), mean=float(d.mean()),
                    mean_a=float(new.loc[idx, col].mean()), mean_b=float(o.loc[idx, col].mean()),
                    max_abs_diff=float(np.abs(d).max()))

    # euclid_text must not depend on the geometry arm it was scored in
    for (ds, proto, ss, ts) in have:
        A = PQ.get((ds, proto, ss, ts, "euclid_text"))
        B = PQ.get((ds, proto, ss, ts, "euclid_text_from_euclidean_run"))
        if A is None or B is None:
            continue
        idx = [q for q in A.index if q in B.index]
        d = A.loc[idx, "hits10"].values - B.loc[idx, "hits10"].values
        add(section="device_check", rule_id=PRIMARY_RID, ontology=ds, protocol=proto, dim=DIM,
            subset_seed=ss, train_seed=ts, seed_arm=arm_of(ss, ts), seed_group=f"s{ss}t{ts}",
            system="euclid_text_lorentzrun_minus_euclideanrun", layer="all",
            query_set="all_qh", metric="QH_parent_hits10", n=len(idx),
            mean=float(d.mean()), max_abs_diff=float(np.abs(d).max()))

    df = pd.DataFrame(rows)

    # ------------------------------------------------------------------ #
    # 7. Holm, two families, both named in the output
    # ------------------------------------------------------------------ #
    df["p_holm"] = np.nan
    df["reject_holm"] = False
    df["holm_family"] = ""

    # (a) cross-ontology family: what is shown side by side in one table cell,
    #     3 ontologies x 2 vs-text contrasts = 6 tests. This is the family under
    #     which HPO's L-zero margin failed in Phase 2.
    m = (df.section == "contrast") & (df.system.isin(["margin_lorentz-euclid_text",
                                                      "margin_euclid-euclid_text"]))
    for key, g in df[m].groupby(["rule_id", "protocol", "metric", "query_set", "layer",
                                 "seed_group"]):
        h = holm_correction(g["p_value"].values)
        df.loc[g.index, "p_holm"] = h["p_adjusted"]
        df.loc[g.index, "reject_holm"] = h["reject"]
        df.loc[g.index, "holm_family"] = "crossont_6"

    # (b) the 5-seed within-ontology family for the L-zero claim: 5 diagonal
    #     seeds x 2 contrasts = 10 tests per ontology.
    m2 = m & (df.layer == "L-zero") & (df.seed_arm.isin(["diagonal", "both"]))
    for key, g in df[m2].groupby(["rule_id", "protocol", "metric", "query_set", "ontology"]):
        h = holm_correction(g["p_value"].values)
        df.loc[g.index, "p_holm_within_ontology"] = h["p_adjusted"]
        df.loc[g.index, "reject_holm_within_ontology"] = h["reject"]
        df.loc[g.index, "holm_family_within_ontology"] = "lzero_5seeds_x_2contrasts"

    lead = ["section", "rule_id", "ontology", "protocol", "dim", "system", "layer",
            "query_set", "metric", "seed_arm", "seed_group", "subset_seed", "train_seed",
            "n", "mean", "lo", "hi", "std", "mean_a", "mean_b", "p_value", "p_holm",
            "reject_holm", "holm_family", "p_holm_within_ontology",
            "reject_holm_within_ontology", "holm_family_within_ontology",
            "std_subset_seed", "std_train_seed", "subset_variance_share", "std_diagonal",
            "n_subset", "n_train", "n_positive", "spread", "per_seed_values",
            "test_unit", "wilcoxon_stat", "n_nonzero", "wilcoxon_p_floor",
            "underpowered_by_construction", "pooled_queries_across_seeds",
            "collapse_flag", "collapse_threshold", "max_abs_diff"]
    df = df.reindex(columns=[c for c in lead if c in df.columns]
                    + [c for c in df.columns if c not in lead])
    df.to_csv(out, index=False)
    print(f"[write] {out}  {len(df)} rows")

    # ---------------- console summary --------------------------------------
    q = df[(df.section == "contrast") & (df.rule_id == PRIMARY_RID)
           & (df.protocol == "inductive") & (df.layer == "L-zero")
           & (df.metric == "QH_parent_hits10") & (df.query_set == "all_qh")
           & (df.seed_arm.isin(["diagonal", "both"]))]
    print("\n== L-zero, inductive, d=256, adaptive@2%, 5 diagonal seeds ==")
    if len(q):
        print(q[["ontology", "system", "seed_group", "n", "mean", "lo", "hi",
                 "p_value", "p_holm", "reject_holm"]].to_string(index=False))
    a = df[(df.section == "seed_agg") & (df.rule_id == PRIMARY_RID)
           & (df.protocol == "inductive") & (df.layer == "L-zero")
           & (df.metric == "QH_parent_hits10") & (df.query_set == "all_qh")
           & (df.seed_arm == "diagonal5")]
    print("\n== seed-level aggregate over the 5 diagonal seeds ==")
    if len(a):
        print(a[["ontology", "system", "n", "mean", "std", "lo", "hi", "n_positive",
                 "p_value"]].to_string(index=False))
    v = df[(df.section == "variance") & (df.rule_id == PRIMARY_RID)
           & (df.protocol == "inductive") & (df.layer == "L-zero")
           & (df.metric == "QH_parent_hits10") & (df.query_set == "all_qh")]
    print("\n== variance decomposition (L-zero margin) ==")
    if len(v):
        print(v[["ontology", "system", "std_subset_seed", "std_train_seed",
                 "subset_variance_share", "std_diagonal"]].to_string(index=False))
    cc = df[(df.section == "collapse_check")]
    if len(cc):
        print("\n== collapse check (lorentz / euclid-twin structural level, layer=all) ==")
        print(cc[["ontology", "protocol", "seed_group", "mean_a", "mean_b", "mean",
                  "collapse_flag"]].to_string(index=False))
    dc = df[df.section == "device_check"]
    if len(dc):
        print("\n== device check: |CPU - GPU| per query, max and mean ==")
        print(dc.groupby(["ontology", "system"])[["mean", "max_abs_diff"]].agg(
            ["mean", "max"]).to_string())


def arm_of(ss, ts):
    if ss == ts:
        return "diagonal"
    if ts == 0:
        return "subset_arm"
    if ss == 0:
        return "train_arm"
    return "other"


if __name__ == "__main__":
    main()
