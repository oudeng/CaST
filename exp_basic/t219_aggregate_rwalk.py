#!/usr/bin/env python
"""T2.19 -- aggregate the three-family capacity curve.

Reads every data_R1/rwalk/<family>_<ds>_<proto>_d<D>_s<S>t<T>/ directory and
emits:

  reports/phase2/family_randomwalk.csv        tidy long
      family, dataset, protocol, dim, seed, layer, metric, n, mean, lo, hi
      (+ params, branch as extra columns)
  data_R1/rwalk/family_randomwalk_tests.csv   per-query paired family contrasts
      within each seed (bootstrap CI of the paired difference + Wilcoxon +
      Holm), which is where genuine significance comes from -- a 3-seed
      Wilcoxon has a p-floor of 0.25 and can never reject.
  reports/phase2/family_randomwalk_seeds.csv  seed-level aggregate
      mean +/- std over seeds and a bootstrap CI of the seed means.

Families:
  rwalk           random walks + SGNS          (this task)
  margin_lorentz  margin-ranking, hyperbolic   (the paper's model)
  margin_euclid   margin-ranking, Euclidean twin (T2.1)
  transe_kg       R0's `euclid_kg`             (per-cell, identical in all cells)
  rwalk_raw       rwalk without L2 normalisation (robustness arm)
  text_baseline   `euclid_text`, no structural embedding at all (reference)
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

ROOT = Path("data_R1/rwalk")
REPORTS = Path("../reports/phase2")
NAME_RE = re.compile(r"^(margin_lorentz|margin_euclid|rwalk|rwalkraw|rwalkdir)_(hpo|do)_"
                     r"(full|holdout|inductive)_d(\d+)_s(\d+)t(\d+)$")
DIMS = [32, 64, 128, 256]
LAYERS = ["all", "L-sub", "L-part", "L-zero"]
# hyem_no_gate is the PURE structural branch -- the object the family comparison
# is about. hyem_soft is the routed system, carried along as the system readout.
BRANCHES = {"hyem_no_gate": "structural", "hyem_soft": "routed"}
QH_METRICS = [("QH_parent_hits10", "hits10"), ("QH_parent_mrr", "rr")]
QE_METRICS = [("QE_hits1", "hits1"), ("QE_hits10", "hits10"), ("QE_mrr", "rr")]
FAMILY_LABEL = {"margin_lorentz": "margin_lorentz", "margin_euclid": "margin_euclid",
                "rwalk": "rwalk", "rwalkraw": "rwalk_raw",
                "rwalkdir": "rwalk_directed"}


def qh_vals(df, layer_of, layer, col):
    qh = df[df["type"] == "QH"].copy()
    qh["layer"] = qh["qid"].map(layer_of)
    if layer != "all":
        qh = qh[qh["layer"] == layer]
    qh = qh.sort_values("qid")
    return qh[col].to_numpy(float), list(qh["qid"])


def qe_vals(df, col):
    qe = df[df["type"] == "QE"].sort_values("qid")
    return qe[col].to_numpy(float), list(qe["qid"])


def main() -> None:
    cells = {}
    for p in sorted(ROOT.iterdir()):
        m = NAME_RE.match(p.name) if p.is_dir() else None
        if not m or not (p / "timing.json").exists():
            continue
        fam, ds, proto, dim, s, t = m.groups()
        cells[(fam, ds, proto, int(dim), int(s))] = p / ds / f"5000_seed{s}"
    print(f"[cells] {len(cells)} finished")

    # ---- stratification + graph size, per (dataset, subset_seed) -----------
    strata, gsize = {}, {}
    for (fam, ds, proto, dim, s), run in cells.items():
        if (ds, s) in strata:
            continue
        meta = load_run(run)
        qs = read_jsonl(run / "queries_test.jsonl")
        qids = [l.strip() for l in open(run / "query_ids_test.txt", encoding="utf-8") if l.strip()]
        for q, qid in zip(qs, qids):
            q["qid"] = qid
        strata[(ds, s)] = {qid: st.layer
                           for qid, st in stratify_queries(qs, meta["id2name"], "QH").items()}
        n_nodes = sum(1 for _ in open(run / "node_ids.txt", encoding="utf-8"))
        gsize[(ds, s)] = (n_nodes, len(pd.read_csv(run / "edges.csv")))
    for k in sorted(strata):
        c = pd.Series(list(strata[k].values())).value_counts().to_dict()
        print(f"  [{k[0]} seed{k[1]}] {gsize[k][0]} nodes / {gsize[k][1]} edges; strata {c}")

    # ---- cache per-query frames --------------------------------------------
    pq = {}
    for key, run in cells.items():
        for meth in list(BRANCHES) + ["euclid_kg", "euclid_text"]:
            f = run / "results" / f"per_query_{meth}.csv"
            if f.exists():
                pq[key + (meth,)] = pd.read_csv(f)

    rows = []

    def emit(family, ds, proto, dim, seed, layer, metric, branch, vals, params):
        e = bootstrap_ci(vals)
        rows.append({"family": family, "dataset": ds, "protocol": proto, "dim": dim,
                     "seed": seed, "layer": layer, "metric": metric, "branch": branch,
                     "n": e.n, "mean": e.mean, "lo": e.lo, "hi": e.hi, "params": params})

    for (fam, ds, proto, dim, s), run in sorted(cells.items()):
        n_nodes = gsize[(ds, s)][0]
        lay = strata[(ds, s)]
        for meth, branch in BRANCHES.items():
            if (fam, ds, proto, dim, s, meth) not in pq:
                continue
            df = pq[(fam, ds, proto, dim, s, meth)]
            for mkey, col in QH_METRICS:
                for layer in LAYERS:
                    v, _ = qh_vals(df, lay, layer, col)
                    emit(FAMILY_LABEL[fam], ds, proto, dim, s, layer,
                         f"{meth}/{mkey}", branch, v, n_nodes * dim)
            for mkey, col in QE_METRICS:
                v, _ = qe_vals(df, col)
                emit(FAMILY_LABEL[fam], ds, proto, dim, s, "all",
                     f"{meth}/{mkey}", branch, v, n_nodes * dim)

        # transe_kg: `euclid_kg` is bit-identical in every family's cell (see
        # t219_verify_alignment.py check C), so emit it once, from the
        # margin_lorentz cell, as its own family.
        if fam == "margin_lorentz" and (fam, ds, proto, dim, s, "euclid_kg") in pq:
            df = pq[(fam, ds, proto, dim, s, "euclid_kg")]
            for mkey, col in QH_METRICS:
                for layer in LAYERS:
                    v, _ = qh_vals(df, lay, layer, col)
                    emit("transe_kg", ds, proto, dim, s, layer,
                         f"hyem_no_gate/{mkey}", "structural", v, n_nodes * dim)
            for mkey, col in QE_METRICS:
                v, _ = qe_vals(df, col)
                emit("transe_kg", ds, proto, dim, s, "all",
                     f"hyem_no_gate/{mkey}", "structural", v, n_nodes * dim)
        # text baseline: no structural embedding; emit once per (ds, proto, seed)
        if fam == "margin_lorentz" and dim == 32 and (fam, ds, proto, dim, s, "euclid_text") in pq:
            df = pq[(fam, ds, proto, dim, s, "euclid_text")]
            for mkey, col in QH_METRICS:
                for layer in LAYERS:
                    v, _ = qh_vals(df, lay, layer, col)
                    emit("text_baseline", ds, proto, 0, s, layer,
                         f"hyem_no_gate/{mkey}", "text", v, 0)
            for mkey, col in QE_METRICS:
                v, _ = qe_vals(df, col)
                emit("text_baseline", ds, proto, 0, s, "all",
                     f"hyem_no_gate/{mkey}", "text", v, 0)

    tidy = pd.DataFrame(rows).sort_values(
        ["metric", "dataset", "protocol", "layer", "family", "dim", "seed"])
    REPORTS.mkdir(parents=True, exist_ok=True)
    tidy.to_csv(REPORTS / "family_randomwalk.csv", index=False)
    print(f"wrote {len(tidy)} rows -> {REPORTS/'family_randomwalk.csv'}")

    # ---- per-query paired family contrasts, within each seed ---------------
    contrasts = [("rwalk", "margin_euclid"), ("rwalk", "margin_lorentz"),
                 ("rwalk", "transe_kg"), ("margin_euclid", "transe_kg"),
                 ("margin_lorentz", "margin_euclid")]

    def frame_of(family, ds, proto, dim, s):
        """per-query frame of a family in the cell (ds, proto, dim, s)."""
        if family == "transe_kg":
            for fam in ("margin_lorentz", "margin_euclid", "rwalk"):
                k = (fam, ds, proto, dim, s, "euclid_kg")
                if k in pq:
                    return pq[k]
            return None
        fam = {v: k for k, v in FAMILY_LABEL.items()}[family]
        return pq.get((fam, ds, proto, dim, s, "hyem_no_gate"))

    trows = []
    keys = sorted({(ds, proto, dim, s) for (_, ds, proto, dim, s) in cells})
    for ds, proto, dim, s in keys:
        lay = strata[(ds, s)]
        for A, B in contrasts:
            fa, fb = frame_of(A, ds, proto, dim, s), frame_of(B, ds, proto, dim, s)
            if fa is None or fb is None:
                continue
            for mkey, col in QH_METRICS:
                for layer in LAYERS:
                    a, qa = qh_vals(fa, lay, layer, col)
                    b, qb = qh_vals(fb, lay, layer, col)
                    assert qa == qb, "paired queries must align"
                    if a.size == 0:
                        continue
                    ea, eb = bootstrap_ci(a), bootstrap_ci(b)
                    diff = paired_bootstrap_diff(a, b)
                    st, p, nnz = wilcoxon_signed_rank(a, b)
                    trows.append({"dataset": ds, "protocol": proto, "dim": dim, "seed": s,
                                  "layer": layer, "metric": f"hyem_no_gate/{mkey}",
                                  "A": A, "B": B, "n": ea.n,
                                  "A_mean": ea.mean, "A_lo": ea.lo, "A_hi": ea.hi,
                                  "B_mean": eb.mean, "B_lo": eb.lo, "B_hi": eb.hi,
                                  "diff_mean": diff.mean, "diff_lo": diff.lo, "diff_hi": diff.hi,
                                  "wilcoxon_stat": st, "p_value": p, "n_nonzero": nnz})
    tests = pd.DataFrame(trows)
    if len(tests):
        # Holm family = one contrast x one metric across the (dataset, protocol,
        # dim, layer) cells it is measured on, pooled over seeds.
        tests["holm_family"] = tests["A"] + "_vs_" + tests["B"] + "|" + tests["metric"]
        tests["p_holm"] = np.nan
        tests["reject_holm"] = False
        for fam, sub in tests.groupby("holm_family"):
            h = holm_correction(sub["p_value"].to_numpy())
            tests.loc[sub.index, "p_holm"] = h["p_adjusted"]
            tests.loc[sub.index, "reject_holm"] = h["reject"]
        # sign consistency of the paired difference across the 3 seeds
        g = tests.groupby(["dataset", "protocol", "dim", "layer", "metric", "A", "B"])
        tests["sign_consistent_across_seeds"] = g["diff_mean"].transform(
            lambda x: bool(np.all(np.sign(x) == np.sign(x.iloc[0])) and x.iloc[0] != 0))
        tests["n_seeds"] = g["seed"].transform("nunique")
        tests = tests.sort_values(["A", "B", "metric", "dataset", "protocol", "layer", "dim", "seed"])
        tests.to_csv(ROOT / "family_randomwalk_tests.csv", index=False)
        print(f"wrote {len(tests)} rows -> {ROOT/'family_randomwalk_tests.csv'}")

    # ---- seed-level aggregate ----------------------------------------------
    grp = ["family", "dataset", "protocol", "dim", "layer", "metric", "branch"]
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
                    # a 2-sided Wilcoxon on n seeds cannot go below 2/2^n
                    "wilcoxon_p_floor": 2.0 / (2.0 ** v.size),
                    "underpowered_by_construction": (2.0 / (2.0 ** v.size)) > 0.05})
        agg.append(rec)
    aggdf = pd.DataFrame(agg).sort_values(["metric", "dataset", "protocol", "layer",
                                           "family", "dim"])
    aggdf.to_csv(REPORTS / "family_randomwalk_seeds.csv", index=False)
    print(f"wrote {len(aggdf)} rows -> {REPORTS/'family_randomwalk_seeds.csv'}")

    # ---- console summary: the capacity curve --------------------------------
    sel = aggdf[(aggdf.metric == "hyem_no_gate/QH_parent_hits10") & (aggdf.layer == "all")]
    for (ds, proto), g in sel.groupby(["dataset", "protocol"]):
        print(f"\n== {ds} / {proto} -- Q-H Parent Hits@10 (structural branch, ALL) ==")
        piv = g.pivot_table(index="family", columns="dim", values="mean")
        print(piv.to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
