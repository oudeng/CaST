#!/usr/bin/env python
"""T1.5 (c): controlled gate-label flipping.

Replaces R0's ext4 noise experiment. R0 perturbed the 768-d unit-norm query
embedding with N(0, sigma^2 I); at sigma=0.1 the noise vector already has 2.77x
the norm of the signal (cos(e_q, e_q + eps) ~ 0.34), so the query itself is
destroyed and the experiment cannot separate "the gate routed the query to the
wrong geometry" from "there is no query left to retrieve with".

Here the query embedding stays *exactly* clean and only the gate's decision is
corrupted, with a known probability p:

    hard routing   the routing direction is flipped (hyperbolic <-> Euclidean)
    soft mixing    alpha is replaced by 1 - alpha

Both systems are reconstructed from the cached candidate pool, and both reduce
to their R0 counterparts at p = 0:
    hard, hyperbolic branch  == alpha=1 re-rank restricted to C_H
                                (= retrieve_hyem_hyperbolic)
    hard, Euclidean branch   == alpha=0 re-rank restricted to C_E
                                (= retrieve_euclidean_text)
    soft                     == per-query alpha = gate score, z-score, on C_H|C_E
                                (= retrieve_soft_mix)
The equivalence is asserted at run time against results/per_query_*.csv.

Five flip seeds per p; the per-query score is averaged over seeds before the
bootstrap so the CI is over queries, and the across-seed spread is reported
separately as a std.

Output: data_R1/alpha/gate_flip.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hyem.eval.candidates import CandidateCache, rerank
from hyem.eval.metrics import hits_at_k, reciprocal_rank
from hyem.eval.stats import (bootstrap_ci, holm_correction, paired_bootstrap_diff,
                             wilcoxon_signed_rank)

CONFIGS = [("hpo", "5000_seed0"), ("hpo", "20000_seed0"),
           ("do", "5000_seed0"), ("do", "20000_seed0")]
PS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
FLIP_SEEDS = [0, 1, 2, 3, 4]
FAMILIES = ["QE", "QH", "QM"]
METRICS = ["hits10", "mrr"]
N_BOOT = 10000
SEED = 12345


def metric_vectors(cache, gold, ranked, k=10):
    h, r = np.empty(len(cache)), np.empty(len(cache))
    for i, (qid, rk) in enumerate(zip(cache.qids, ranked)):
        g = set(gold[qid]["pos"])
        h[i] = hits_at_k(rk, g, k)
        r[i] = reciprocal_rank(rk, g)
    return {"hits10": h, "mrr": r}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescore_dir", default="data_R1/rescore")
    ap.add_argument("--out_dir", default="data_R1/alpha")
    ap.add_argument("--scheme", default="zscore",
                    help="score-alignment scheme for the soft system (R0 ships zscore)")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, cmp_rows = [], []

    for ds, sub in CONFIGS:
        print(f"[flip] {ds}/{sub}")
        base = Path(args.rescore_dir) / ds / sub
        cache = CandidateCache.load(base / "cache" / "candidates_test.npz")
        gold = json.loads((base / "cache" / "gold_test.json").read_text())
        gate = json.loads((base / "cache" / "gate_scores_test.json").read_text())
        alpha0 = np.array([gate[q] for q in cache.qids], dtype=np.float64)
        qt = np.asarray(cache.qtypes)

        # the two hard branches, computed once
        rk_hyp = rerank(cache, 1.0, scheme="zscore", candidate_source="C_H", k=10)
        rk_euc = rerank(cache, 0.0, scheme="zscore", candidate_source="C_E", k=10)
        m_hyp = metric_vectors(cache, gold, rk_hyp)
        m_euc = metric_vectors(cache, gold, rk_euc)

        # sanity: the reconstructed branches must reproduce R0 exactly
        ref_h = pd.read_csv(base / "results" / "per_query_hyem_no_gate.csv").set_index("qid").loc[cache.qids]
        ref_e = pd.read_csv(base / "results" / "per_query_euclid_text.csv").set_index("qid").loc[cache.qids]
        assert np.abs(m_hyp["mrr"] - ref_h["rr"].values).max() < 1e-9, "hyperbolic branch drift"
        assert np.abs(m_euc["mrr"] - ref_e["rr"].values).max() < 1e-9, "euclidean branch drift"

        route0 = alpha0 >= 0.5                       # True -> hyperbolic

        # per (p, seed) per-query metric vectors
        cell = {}                                    # (system, p) -> {metric: (n_seed, n_q)}
        for p in PS:
            seeds = [FLIP_SEEDS[0]] if p == 0.0 else FLIP_SEEDS
            acc = {"hard": {m: [] for m in METRICS}, "soft": {m: [] for m in METRICS}}
            for s in seeds:
                rng = np.random.default_rng(1000 * s + int(round(p * 100)))
                flip = rng.random(len(cache)) < p
                route = np.logical_xor(route0, flip)
                for m in METRICS:
                    acc["hard"][m].append(np.where(route, m_hyp[m], m_euc[m]))
                a = np.where(flip, 1.0 - alpha0, alpha0)
                rk = rerank(cache, a, scheme=args.scheme, candidate_source="C_H|C_E", k=10)
                ms = metric_vectors(cache, gold, rk)
                for m in METRICS:
                    acc["soft"][m].append(ms[m])
            for syst in ("hard", "soft"):
                cell[(syst, p)] = {m: np.stack(acc[syst][m]) for m in METRICS}

        for fam in FAMILIES:
            mask = qt == fam
            n = int(mask.sum())
            for metric in METRICS:
                base_mean = {syst: cell[(syst, 0.0)][metric][:, mask].mean()
                             for syst in ("hard", "soft")}
                pvals, recs = [], []
                for p in PS:
                    for syst in ("hard", "soft"):
                        A = cell[(syst, p)][metric][:, mask]      # (n_seed, n_q)
                        per_seed = A.mean(axis=1)
                        per_query = A.mean(axis=0)
                        est = bootstrap_ci(per_query, n_boot=N_BOOT, seed=SEED)
                        rows.append({
                            "dataset": ds, "subset": sub, "system": syst, "p": p,
                            "family": fam, "metric": metric, "n_query": n,
                            "n_seed": A.shape[0],
                            "mean": float(per_seed.mean()),
                            "seed_std": float(per_seed.std(ddof=1)) if A.shape[0] > 1 else 0.0,
                            "boot_lo": est.lo, "boot_hi": est.hi,
                            "retention": float(per_seed.mean() / base_mean[syst])
                            if base_mean[syst] > 0 else float("nan"),
                        })
                    # paired soft - hard on the seed-averaged per-query scores
                    a = cell[("soft", p)][metric][:, mask].mean(axis=0)
                    b = cell[("hard", p)][metric][:, mask].mean(axis=0)
                    d = paired_bootstrap_diff(a, b, n_boot=N_BOOT, seed=SEED)
                    _, pv, nz = wilcoxon_signed_rank(a, b)
                    recs.append({"dataset": ds, "subset": sub, "p": p, "family": fam,
                                 "metric": metric, "n_query": n,
                                 "soft_mean": float(a.mean()), "hard_mean": float(b.mean()),
                                 "soft_minus_hard": d.mean, "diff_lo": d.lo, "diff_hi": d.hi,
                                 "wilcoxon_p": pv, "n_nonzero": nz,
                                 "soft_retention": float(a.mean() / base_mean["soft"])
                                 if base_mean["soft"] > 0 else float("nan"),
                                 "hard_retention": float(b.mean() / base_mean["hard"])
                                 if base_mean["hard"] > 0 else float("nan")})
                    pvals.append(pv)
                hc = holm_correction(pvals)
                for r, padj, rej in zip(recs, hc["p_adjusted"], hc["reject"]):
                    r["p_holm"] = float(padj)
                    r["reject_holm"] = bool(rej)
                    r["holm_family_size"] = hc["n_tests"]
                cmp_rows.extend(recs)

    pd.DataFrame(rows).to_csv(out / "gate_flip.csv", index=False)
    pd.DataFrame(cmp_rows).to_csv(out / "gate_flip_soft_vs_hard.csv", index=False)
    print(f"[done] {len(rows)} rows -> {out/'gate_flip.csv'}")


if __name__ == "__main__":
    main()
