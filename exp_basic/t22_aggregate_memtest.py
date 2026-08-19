#!/usr/bin/env python
"""Aggregate the T2.2 memorization-test runs.

Three supervision protocols x four embedding dimensions x two ontologies:

  full        transductive, R0/Phase-1 -- L_hier sees every is-a edge
  holdout     T2.2b -- edges whose child is a test node are removed from L_hier
  inductive   T2.2c -- test nodes removed from the training graph AND from the
              retrieval target set

Outputs (all under --memtest_root):

  memorization_test.csv        tidy long: one row per
                               dataset x protocol x dim x method x layer x
                               metric x query_set, with n and a bootstrap 95% CI
  memorization_tests_paired.csv  paired Wilcoxon + paired bootstrap for the two
                               families of comparisons, Holm-corrected within
                               each family:
                                 F1  d=256 vs d=32 inside each protocol
                                     ("is there a capacity gain at all?")
                                 F2  holdout / inductive vs full at each d
                                     ("how much of it survives?")
  memorization_gain_retention.csv  the headline number: the d32->d256 gain under
                               each protocol as a fraction of the gain under
                               `full`.

Query sets. Under `inductive` a Q-H query is unanswerable if every one of its
gold parents is a test-split node, because those nodes are not in the index.
Those queries are DROPPED and the drop rate is reported. Every cross-protocol
comparison is run on the surviving subset ("inductive_eval") so the three
protocols are compared on identical queries; the within-protocol d-sweep is
also reported on the full Q-H set ("all_qh") for continuity with Phase 1.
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

SUB = "5000_seed0"
NAME_RE = re.compile(r"^(hpo|do)_(full|holdout|inductive)_d(\d+)$")
METHODS = ["hyem_no_gate", "hyem_soft", "hyem_hard", "hyp_noR", "euclid_text", "euclid_kg"]
HEAD_METHODS = ["hyem_no_gate", "hyem_soft"]
LAYERS = ["all", "L-sub", "L-part", "L-zero"]
PROTOCOLS = ["full", "holdout", "inductive"]


def dataset_context(run: Path) -> dict:
    """Per-dataset facts that do not depend on the protocol or on d."""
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
    # answerable under the inductive protocol == at least one gold parent is a
    # node the model saw during training (i.e. not a test-split node)
    answerable = {q["qid"] for q in qh
                  if any(p not in test_nodes for p in q.get("pos_ids", []))}
    edges = pd.read_csv(run / "edges.csv")[["parent", "child"]].values
    node2idx = json.loads((run / "node2idx.json").read_text(encoding="utf-8"))
    test_idx = np.array(sorted(node2idx[n] for n in test_nodes if n in node2idx))
    child_is_test = np.isin(edges[:, 1], test_idx)
    return {
        "layer_of": layer_of,
        "n_qh": len(qh),
        "answerable": answerable,
        "n_answerable": len(answerable),
        "drop_rate": 1.0 - len(answerable) / max(1, len(qh)),
        "n_nodes": len(node2idx), "n_test_nodes": len(test_idx),
        "n_edges": int(edges.shape[0]),
        "n_edges_child_test": int(child_is_test.sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--memtest_root", default="data_R1/memtest")
    args = ap.parse_args()
    root = Path(args.memtest_root)

    cfg_dirs = sorted(p for p in root.iterdir()
                      if p.is_dir() and NAME_RE.match(p.name) and (p / "timing.json").exists())
    ctx: dict[str, dict] = {}
    per_query: dict[tuple, pd.DataFrame] = {}   # (ds, proto, dim, method) -> df
    rows = []

    for cdir in cfg_dirs:
        ds, proto, dim = NAME_RE.match(cdir.name).groups()
        dim = int(dim)
        run = cdir / ds / SUB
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
            per_query[(ds, proto, dim, method)] = qh.set_index("qid")

            for qset, sel in (("all_qh", qh),
                              ("inductive_eval", qh[qh["qid"].isin(c["answerable"])])):
                for lay in LAYERS:
                    v = sel if lay == "all" else sel[sel["layer"] == lay]
                    e = bootstrap_ci(v["hits10"].values)
                    rows.append({"dataset": ds, "protocol": proto, "dim": dim,
                                 "method": method, "layer": lay, "query_set": qset,
                                 "metric": "QH_parent_hits10", "n": e.n,
                                 "mean": e.mean, "lo": e.lo, "hi": e.hi})
            qe = df[df["type"] == "QE"]
            e = bootstrap_ci(qe["hits10"].values)
            rows.append({"dataset": ds, "protocol": proto, "dim": dim, "method": method,
                         "layer": "all", "query_set": "all_qe", "metric": "QE_hits10",
                         "n": e.n, "mean": e.mean, "lo": e.lo, "hi": e.hi})

    out = pd.DataFrame(rows)
    out.to_csv(root / "memorization_test.csv", index=False)
    print(f"wrote {len(out)} rows -> {root/'memorization_test.csv'}")

    dims = sorted({k[2] for k in per_query})
    d_lo, d_hi = min(dims), max(dims)

    # ---------------- family F1: d=256 vs d=32 inside each protocol -----------
    f1 = []
    for ds in sorted(ctx):
        for proto in PROTOCOLS:
            for method in HEAD_METHODS:
                for qset in ("all_qh", "inductive_eval"):
                    a = per_query.get((ds, proto, d_hi, method))
                    b = per_query.get((ds, proto, d_lo, method))
                    if a is None or b is None:
                        continue
                    idx = sorted(set(a.index) & set(b.index))
                    if qset == "inductive_eval":
                        idx = [q for q in idx if q in ctx[ds]["answerable"]]
                    va, vb = a.loc[idx, "hits10"].values, b.loc[idx, "hits10"].values
                    dd = paired_bootstrap_diff(va, vb)
                    stat, p, nz = wilcoxon_signed_rank(va, vb)
                    f1.append({"family": "F1_dim", "dataset": ds, "protocol": proto,
                               "method": method, "query_set": qset,
                               "system_a": f"d{d_hi}", "system_b": f"d{d_lo}", "n": len(idx),
                               "mean_a": float(va.mean()), "mean_b": float(vb.mean()),
                               "diff_mean": dd.mean, "diff_lo": dd.lo, "diff_hi": dd.hi,
                               "wilcoxon_stat": stat, "p_value": p, "n_nonzero": nz})

    # ---------------- family F2: holdout / inductive vs full ------------------
    f2 = []
    for ds in sorted(ctx):
        for dim in dims:
            for method in HEAD_METHODS:
                base = per_query.get((ds, "full", dim, method))
                if base is None:
                    continue
                for proto in ("holdout", "inductive"):
                    a = per_query.get((ds, proto, dim, method))
                    if a is None:
                        continue
                    # always compared on the inductive-answerable subset so the
                    # three protocols see identical queries
                    idx = [q for q in sorted(set(a.index) & set(base.index))
                           if q in ctx[ds]["answerable"]]
                    va, vb = a.loc[idx, "hits10"].values, base.loc[idx, "hits10"].values
                    dd = paired_bootstrap_diff(va, vb)
                    stat, p, nz = wilcoxon_signed_rank(va, vb)
                    f2.append({"family": "F2_protocol", "dataset": ds, "protocol": proto,
                               "method": method, "query_set": "inductive_eval",
                               "system_a": proto, "system_b": "full", "dim": dim,
                               "n": len(idx), "mean_a": float(va.mean()),
                               "mean_b": float(vb.mean()),
                               "diff_mean": dd.mean, "diff_lo": dd.lo, "diff_hi": dd.hi,
                               "wilcoxon_stat": stat, "p_value": p, "n_nonzero": nz})

    # ---------------- family F3: HyEm vs the trivial text retriever -----------
    # The paper's claim is not "Q-H improves with d", it is "HyEm beats a plain
    # text index on hierarchy queries". `euclid_text` uses no graph supervision
    # whatsoever, so it is the only baseline the edge holdout cannot move.
    f3 = []
    for ds in sorted(ctx):
        for proto in PROTOCOLS:
            for dim in dims:
                ref = per_query.get((ds, proto, dim, "euclid_text"))
                if ref is None:
                    continue
                for method in HEAD_METHODS:
                    a = per_query.get((ds, proto, dim, method))
                    if a is None:
                        continue
                    idx = [q for q in sorted(set(a.index) & set(ref.index))
                           if q in ctx[ds]["answerable"]]
                    va, vb = a.loc[idx, "hits10"].values, ref.loc[idx, "hits10"].values
                    dd = paired_bootstrap_diff(va, vb)
                    stat, p, nz = wilcoxon_signed_rank(va, vb)
                    f3.append({"family": "F3_vs_text", "dataset": ds, "protocol": proto,
                               "method": method, "query_set": "inductive_eval",
                               "system_a": method, "system_b": "euclid_text", "dim": dim,
                               "n": len(idx), "mean_a": float(va.mean()),
                               "mean_b": float(vb.mean()),
                               "diff_mean": dd.mean, "diff_lo": dd.lo, "diff_hi": dd.hi,
                               "wilcoxon_stat": stat, "p_value": p, "n_nonzero": nz})

    tests = []
    for fam in (f1, f2, f3):
        if not fam:
            continue
        df = pd.DataFrame(fam)
        h = holm_correction(df["p_value"].values)
        df["p_holm"] = h["p_adjusted"]
        df["reject_holm_0.05"] = h["reject"]
        df["n_tests_in_family"] = h["n_tests"]
        tests.append(df)
    tdf = pd.concat(tests, ignore_index=True)
    tdf.to_csv(root / "memorization_tests_paired.csv", index=False)
    print(f"wrote {len(tdf)} rows -> {root/'memorization_tests_paired.csv'}")

    # ---------------- gain retention ------------------------------------------
    ret = []
    for ds in sorted(ctx):
        for method in HEAD_METHODS:
            for qset in ("all_qh", "inductive_eval"):
                g = {}
                for proto in PROTOCOLS:
                    r = tdf[(tdf.family == "F1_dim") & (tdf.dataset == ds)
                            & (tdf.protocol == proto) & (tdf.method == method)
                            & (tdf.query_set == qset)]
                    if len(r):
                        g[proto] = r.iloc[0]
                if "full" not in g:
                    continue
                base = g["full"]["diff_mean"]
                for proto in PROTOCOLS:
                    if proto not in g:
                        continue
                    r = g[proto]
                    ret.append({
                        "dataset": ds, "method": method, "query_set": qset,
                        "protocol": proto, "n": int(r["n"]),
                        f"mean_d{d_lo}": r["mean_b"], f"mean_d{d_hi}": r["mean_a"],
                        "gain": r["diff_mean"], "gain_lo": r["diff_lo"], "gain_hi": r["diff_hi"],
                        "gain_full": base,
                        "retained_frac": float(r["diff_mean"] / base) if base else float("nan"),
                        "p_holm": r["p_holm"], "significant": bool(r["reject_holm_0.05"]),
                    })
    rdf = pd.DataFrame(ret)
    rdf.to_csv(root / "memorization_gain_retention.csv", index=False)
    print(f"wrote {len(rdf)} rows -> {root/'memorization_gain_retention.csv'}")

    meta = {ds: {k: v for k, v in c.items() if k not in ("layer_of", "answerable")}
            for ds, c in ctx.items()}
    (root / "memtest_context.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
