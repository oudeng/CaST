#!/usr/bin/env python
"""T2.5.5 -- the capacity threshold is set by the text baseline, not by the model.

WHAT THIS REPLACES
------------------
R0 claimed a dataset-independent d* = 128 at which hyperbolic capacity "kicks
in". That claim is wrong: the dimension at which the structural branch overtakes
a plain text index on the L-zero stratum is 32 on GO, 128 on DO and 256 on HPO,
and the ordering is exactly the ordering of how HIGH the text baseline sits on
that stratum in that ontology. The threshold is a property of the BASELINE, not
a capacity phase transition of the model.

THE RELATION
  x  the text baseline's L-zero Q-H Parent Hits@10 in that ontology at that scale
  y  the smallest d in {32, 64, 128, 256} at which the structural branch's
     L-zero mean exceeds that baseline
Six points: {HPO, DO, GO} x {5k subset, full ontology}. Six points cannot
support a functional form; the script therefore reports the ORDERING and the
MONOTONICITY (exact permutation test over the 720 orderings) as the primary
result, and any fitted curve only as an illustration, explicitly labelled.

STRATIFICATION. Pre-registered adaptive rule, theta = 2% (decision D12), passed
explicitly via `stopwords=`; `default` computed alongside for the supplement.

SIGNIFICANCE. Per-query paired tests WITHIN each seed (n = 200-1100 Q-H
queries), Holm-corrected across the systems/ontologies shown side by side. Two
thresholds are reported and both are in the CSV:
  d_min_point  smallest d whose seed-mean margin is positive
  d_min_sig    smallest d that is positive AND Holm-significant in every seed
The figure uses d_min_point; d_min_sig is the conservative companion.

Reads (never writes): data_R1/gocap.
Writes: reports/phase2_5/go_capacity_threshold.csv
        reports/phase2_5/fig_threshold_vs_baseline.{pdf,png}
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from itertools import permutations, product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hyem.eval.stats import (bootstrap_ci, holm_correction, paired_bootstrap_diff,
                             wilcoxon_signed_rank)
from hyem.eval.stratify import load_run, make_stopwords, stratify_queries
from hyem.io import read_jsonl

CELL = re.compile(r"^(hpo|do|go)_n(\d+)_(lorentz|euclidean)_(inductive|full)"
                  r"_d(\d+)_s(\d+)t(\d+)$")
DIMS = [32, 64, 128, 256]
SEEDS = [0, 1, 2]
PROTOCOL = "inductive"
SCALES = {"5k": 5000, "full": {"hpo": 20000, "do": 20000, "go": 60000}}
METRIC_COL = "hits10"
METRIC = "QH_parent_hits10"
RULES = [("adaptive", 0.02), ("default", None)]
SYSTEMS = {"margin_lorentz": ("lorentz", "hyem_no_gate"),
           "margin_euclid": ("euclidean", "hyem_no_gate"),
           "euclid_text": ("lorentz", "euclid_text")}
STRUCTURAL = ["margin_lorentz", "margin_euclid"]


def rule_id(rule, thr):
    return rule if thr is None else f"{rule}@{thr:g}"


RIDS = [rule_id(r, t) for r, t in RULES]
PRIMARY_RID = rule_id("adaptive", 0.02)


def subset_of(ds: str, scale: str) -> int:
    return 5000 if scale == "5k" else SCALES["full"][ds]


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
    answerable = {q["qid"] for q in qh
                  if any(p not in test_nodes for p in q.get("pos_ids", []))}
    labels = list(id2name.values())
    layer_of = {}
    for rule, thr in RULES:
        sw = make_stopwords(rule, labels=labels, threshold=thr if thr is not None else 0.02)
        st = stratify_queries(queries, id2name, "QH", stopwords=sw)
        layer_of[rule_id(rule, thr)] = {qid: s.layer for qid, s in st.items()}
    return {"layer_of": layer_of, "answerable": answerable, "n_qh": len(qh)}


def load(roots):
    """-> PQ[(ds, scale, d, seed, system)], CTX[(ds, scale, seed)]

    Reads several run trees. data_R1/gocap holds the d-sweep this task ran;
    data_R1/seeds5 holds the (full scale, d=256) cells T2.5.4 ran, which are
    produced by the same runner, on the same device, from the same bases, so
    they complete the grid without being run twice.
    """
    PQ, CTX = {}, {}
    cdirs = [p for root in roots if root.exists()
             for p in sorted(root.iterdir()) if p.is_dir() and CELL.match(p.name)]
    for cdir in cdirs:
        ds, sub_s, geom, proto, d, ss, ts = CELL.match(cdir.name).groups()
        sub_s, d, ss, ts = int(sub_s), int(d), int(ss), int(ts)
        if proto != PROTOCOL or ss != ts or ss not in SEEDS or d not in DIMS:
            continue
        for scale in ("5k", "full"):
            sub = subset_of(ds, scale)
            if sub != sub_s:
                continue
            run = cdir / ds / f"{sub}_seed{ss}"
            if not (run / "results" / "summary.csv").exists():
                continue
            if (ds, scale, ss) not in CTX:
                CTX[(ds, scale, ss)] = run_context(run)
            for sysname, (g, stem) in SYSTEMS.items():
                if g != geom:
                    continue
                f = run / "results" / f"per_query_{stem}.csv"
                if not f.exists():
                    continue
                df = pd.read_csv(f)
                PQ[(ds, scale, d, ss, sysname)] = df[df["type"] == "QH"].set_index("qid")
    return PQ, CTX


def lzero_index(ctx, frame, rid):
    lay = ctx["layer_of"][rid]
    return [q for q in frame.index if lay.get(q) == "L-zero"]


def exact_monotone_p(x, y):
    """Two-sided exact permutation p for Spearman rho, n! <= 720 here."""
    from scipy.stats import spearmanr
    r0 = spearmanr(x, y).correlation
    ys = list(y)
    perms = list(permutations(range(len(ys))))
    rs = np.array([spearmanr(x, [ys[i] for i in p]).correlation for p in perms])
    return float(r0), float(np.mean(np.abs(rs) >= abs(r0) - 1e-12)), len(perms)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="CAST_ROOT/code_HyEm")
    ap.add_argument("--roots", nargs="+", default=["data_R1/gocap", "data_R1/seeds5"])
    ap.add_argument("--out_dir", default="CAST_ROOT/reports/phase2_5")
    args = ap.parse_args()
    repo, out = Path(args.repo), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    PQ, CTX = load([repo / r for r in args.roots])
    if not PQ:
        print("[fatal] no cells loaded")
        return
    print(f"[load] {len(PQ)} per-query frames, {len(CTX)} contexts")

    rows = []

    def add(**kw):
        rows.append(kw)

    onts = ["hpo", "do", "go"]
    scales = ["5k", "full"]

    # ------------------------------------------------------------------ #
    # 1. the text baseline's height on L-zero (the x axis)
    # ------------------------------------------------------------------ #
    # euclid_text does not depend on d in any way that matters here (the text
    # index is built from the frozen S-BioBERT vectors), but it IS re-scored in
    # every cell, so the value is averaged over the d grid as well as the seeds
    # and the spread across d is reported as a consistency check.
    for ds, scale, rid in product(onts, scales, RIDS):
        vals, per_cell = [], []
        for d, s in product(DIMS, SEEDS):
            fr = PQ.get((ds, scale, d, s, "euclid_text"))
            if fr is None:
                continue
            idx = lzero_index(CTX[(ds, scale, s)], fr, rid)
            if len(idx) < 2:
                continue
            vals.append(fr.loc[idx, METRIC_COL].values)
            per_cell.append(float(fr.loc[idx, METRIC_COL].mean()))
        if not vals:
            continue
        v = np.concatenate(vals)
        e = bootstrap_ci(v)
        add(section="baseline", rule_id=rid, ontology=ds, scale=scale, dim=np.nan,
            system="euclid_text", layer="L-zero", metric=METRIC, seed="pooled",
            n=e.n, mean=e.mean, lo=e.lo, hi=e.hi,
            std_across_cells=float(np.std(per_cell, ddof=1)) if len(per_cell) > 1 else np.nan,
            n_cells=len(per_cell))

    # ------------------------------------------------------------------ #
    # 2. per (ontology, scale, d, system, seed): L-zero margin over the baseline
    # ------------------------------------------------------------------ #
    for ds, scale, d, s, sysname, rid in product(onts, scales, DIMS, SEEDS, STRUCTURAL, RIDS):
        A, B = PQ.get((ds, scale, d, s, sysname)), PQ.get((ds, scale, d, s, "euclid_text"))
        if A is None or B is None:
            continue
        ctx = CTX[(ds, scale, s)]
        idx = [q for q in lzero_index(ctx, A, rid) if q in B.index]
        if len(idx) < 2:
            continue
        va, vb = A.loc[idx, METRIC_COL].values, B.loc[idx, METRIC_COL].values
        dd = paired_bootstrap_diff(va, vb)
        stat, p, nz = wilcoxon_signed_rank(va, vb)
        add(section="margin", rule_id=rid, ontology=ds, scale=scale, dim=d,
            system=f"{sysname}-euclid_text", layer="L-zero", metric=METRIC, seed=str(s),
            n=len(idx), mean=dd.mean, lo=dd.lo, hi=dd.hi,
            mean_a=float(va.mean()), mean_b=float(vb.mean()),
            p_value=p, wilcoxon_stat=stat, n_nonzero=nz, test_unit="query")

    df = pd.DataFrame(rows)

    # Holm within (rule, layer, metric, seed, dim): the family shown side by side
    # is 3 ontologies x 2 scales x 2 structural systems = 12 tests at a given d.
    df["p_holm"] = np.nan
    df["reject_holm"] = False
    m = df.section == "margin"
    for _, g in df[m].groupby(["rule_id", "dim", "seed"]):
        h = holm_correction(g["p_value"].values)
        df.loc[g.index, "p_holm"] = h["p_adjusted"]
        df.loc[g.index, "reject_holm"] = h["reject"]

    # ------------------------------------------------------------------ #
    # 3. seed aggregate per (ontology, scale, d, system) and the thresholds
    # ------------------------------------------------------------------ #
    agg_rows, thr_rows = [], []
    for ds, scale, sysname, rid in product(onts, scales, STRUCTURAL, RIDS):
        sub = df[(df.section == "margin") & (df.rule_id == rid) & (df.ontology == ds)
                 & (df.scale == scale) & (df.system == f"{sysname}-euclid_text")]
        if not len(sub):
            continue
        d_point, d_sig = np.nan, np.nan
        for d in DIMS:
            g = sub[sub.dim == d]
            if not len(g):
                continue
            vals = g["mean"].values
            e = bootstrap_ci(vals)
            agg_rows.append(dict(
                section="margin_agg", rule_id=rid, ontology=ds, scale=scale, dim=d,
                system=f"{sysname}-euclid_text", layer="L-zero", metric=METRIC,
                seed="seedagg", n=len(vals), mean=float(vals.mean()), lo=e.lo, hi=e.hi,
                std=float(vals.std(ddof=1)) if len(vals) > 1 else np.nan,
                n_positive=int((vals > 0).sum()), n_seeds=len(vals),
                n_holm_significant_positive=int(((g["reject_holm"]) & (g["mean"] > 0)).sum()),
                mean_a=float(g["mean_a"].mean()), mean_b=float(g["mean_b"].mean()),
                test_unit="seed", wilcoxon_p_floor=2.0 / 2 ** len(vals),
                underpowered_by_construction=True))
            if np.isnan(d_point) and vals.mean() > 0:
                d_point = d
            if (np.isnan(d_sig) and len(vals)
                    and int(((g["reject_holm"]) & (g["mean"] > 0)).sum()) == len(vals)):
                d_sig = d
        base = df[(df.section == "baseline") & (df.rule_id == rid)
                  & (df.ontology == ds) & (df.scale == scale)]
        thr_rows.append(dict(
            section="threshold", rule_id=rid, ontology=ds, scale=scale,
            system=f"{sysname}-euclid_text", layer="L-zero", metric=METRIC, seed="seedagg",
            baseline_lzero=float(base["mean"].iloc[0]) if len(base) else np.nan,
            baseline_lo=float(base["lo"].iloc[0]) if len(base) else np.nan,
            baseline_hi=float(base["hi"].iloc[0]) if len(base) else np.nan,
            d_min_point=d_point, d_min_sig=d_sig,
            d_grid=";".join(str(d) for d in DIMS),
            n_seeds=len(sub["seed"].unique())))
    df = pd.concat([df, pd.DataFrame(agg_rows), pd.DataFrame(thr_rows)], ignore_index=True)

    # ------------------------------------------------------------------ #
    # 4. the relation itself: ordering and monotonicity, not a fitted law
    # ------------------------------------------------------------------ #
    fit_rows = []
    for rid, sysname in product(RIDS, STRUCTURAL):
        t = df[(df.section == "threshold") & (df.rule_id == rid)
               & (df.system == f"{sysname}-euclid_text")].dropna(subset=["baseline_lzero"])
        for ycol in ["d_min_point", "d_min_sig"]:
            tt = t.dropna(subset=[ycol])
            if len(tt) < 4:
                continue
            x = tt["baseline_lzero"].values.astype(float)
            y = tt[ycol].values.astype(float)
            rho, p_perm, n_perm = exact_monotone_p(x, y)
            # illustrative OLS on log2 d (NOT a claim; see the docstring)
            ly = np.log2(y)
            A = np.vstack([x, np.ones_like(x)]).T
            coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
            pred = A @ coef
            ss_res = float(((ly - pred) ** 2).sum())
            ss_tot = float(((ly - ly.mean()) ** 2).sum())
            fit_rows.append(dict(
                section="relation", rule_id=rid, system=f"{sysname}-euclid_text",
                threshold_kind=ycol, n=len(tt),
                spearman_rho=rho, permutation_p=p_perm, n_permutations=n_perm,
                ols_log2d_slope=float(coef[0]), ols_log2d_intercept=float(coef[1]),
                ols_log2d_r2=float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
                points=";".join(f"{o}/{s}:{bx:.3f}->{by:.0f}"
                                for o, s, bx, by in zip(tt.ontology, tt.scale, x, y)),
                caveat=("6 points, and the two scales of one ontology are nested "
                        "subsets of the same vocabulary, so the effective n is "
                        "below 6; ordering/monotonicity only")))
    df = pd.concat([df, pd.DataFrame(fit_rows)], ignore_index=True)

    lead = ["section", "rule_id", "ontology", "scale", "dim", "system", "layer",
            "metric", "seed", "n", "mean", "lo", "hi", "std", "mean_a", "mean_b",
            "baseline_lzero", "baseline_lo", "baseline_hi", "d_min_point", "d_min_sig",
            "n_positive", "n_seeds", "n_holm_significant_positive",
            "p_value", "p_holm", "reject_holm", "spearman_rho", "permutation_p",
            "ols_log2d_slope", "ols_log2d_intercept", "ols_log2d_r2", "points",
            "threshold_kind", "caveat", "test_unit", "wilcoxon_stat", "n_nonzero",
            "wilcoxon_p_floor", "underpowered_by_construction",
            "std_across_cells", "n_cells", "d_grid", "n_permutations"]
    df = df.reindex(columns=[c for c in lead if c in df.columns]
                    + [c for c in df.columns if c not in lead])
    p_csv = out / "go_capacity_threshold.csv"
    df.to_csv(p_csv, index=False)
    print(f"[write] {p_csv}  {len(df)} rows")

    # ---------------- console ----------------------------------------------
    print("\n== L-zero text baseline height (adaptive@2%) ==")
    b = df[(df.section == "baseline") & (df.rule_id == PRIMARY_RID)]
    print(b[["ontology", "scale", "n", "mean", "lo", "hi", "std_across_cells"]]
          .to_string(index=False))
    print("\n== L-zero margin over the baseline, seed-mean by d (adaptive@2%) ==")
    a = df[(df.section == "margin_agg") & (df.rule_id == PRIMARY_RID)]
    if len(a):
        print(a.pivot_table(index=["ontology", "scale", "system"], columns="dim",
                            values="mean").to_string(float_format=lambda v: f"{v:+.3f}"))
    print("\n== thresholds (adaptive@2%) ==")
    t = df[(df.section == "threshold") & (df.rule_id == PRIMARY_RID)]
    print(t[["ontology", "scale", "system", "baseline_lzero", "d_min_point", "d_min_sig"]]
          .to_string(index=False))
    print("\n== relation ==")
    r = df[df.section == "relation"]
    if len(r):
        print(r[["rule_id", "system", "threshold_kind", "n", "spearman_rho",
                 "permutation_p", "ols_log2d_slope", "ols_log2d_r2"]].to_string(index=False))


if __name__ == "__main__":
    main()
