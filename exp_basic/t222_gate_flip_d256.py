#!/usr/bin/env python
"""T2.22: controlled gate-flip at d=256, both geometries.

Phase 1's T1.5(c) (scripts/15_gate_flip_R1.py) ran the controlled flip only on
the d=32 R0 artefacts. Two things changed since:

  * the alpha sweep after the d-repair showed alpha* moves from 0.0-0.3 (d=32)
    to 0.5-0.8 (d=256), so the "flipping the gate *improves* Q-H" artefact of
    d=32 -- caused by the gate sitting on the wrong side of the optimum -- may
    or may not survive;
  * Block A' returned G0 (geometry-neutral), so any robustness claim has to be
    shown to be a property of the *mixing mechanism*, not of curvature. Hence
    every cell is run for both `lorentz` and its equal-capacity `euclidean`
    twin, which share bit-identical data, splits, text embeddings and gate.

Design, unchanged from T1.5(c): the query embedding e_q is never touched; only
the gate DECISION is corrupted with probability p.

    hard routing   the routing direction is flipped (hyperbolic <-> Euclidean)
    soft mixing    alpha is replaced by 1 - alpha

Both systems are reconstructed from the cached candidate pool and both reduce
to the shipped pipeline at p = 0; the equivalence is asserted at run time
against data_R1/geomctl/<cell>/.../results/per_query_*.csv.

Outputs (all under reports/phase2/ and data_R1/gflip256/):
  gate_flip_d256.csv                 tidy long, one row per (geometry, dataset,
                                     system, p, flip_seed, family, metric)
  gate_flip_d256_soft_vs_hard.csv    paired soft - hard per cell
  gate_flip_d256_geometry_diff.csv   paired (soft-hard)_lorentz - (soft-hard)_twin
  gate_flip_d256_alpha_star.csv      empirical alpha* per family (context for Q1)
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

GEOMS = ["lorentz", "euclidean"]
DATASETS = ["hpo", "do"]
SUB = "5000_seed0"
PS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
FLIP_SEEDS = [0, 1, 2, 3, 4]
FAMILIES = ["QE", "QH", "QM"]
METRICS = ["hits10", "mrr"]
ALPHA_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
N_BOOT = 10000
SEED = 12345


def metric_vectors(cache, gold, ranked, k=10):
    h, r = np.empty(len(cache)), np.empty(len(cache))
    for i, (qid, rk) in enumerate(zip(cache.qids, ranked)):
        g = set(gold[qid]["pos"])
        h[i] = hits_at_k(rk, g, k)
        r[i] = reciprocal_rank(rk, g)
    return {"hits10": h, "mrr": r}


def load_cell(gflip_root: Path, geomctl_root: Path, geom: str, ds: str, dim: int):
    cell = f"{geom}_{ds}_dim{dim}"
    base = gflip_root / cell / ds / SUB
    ref = geomctl_root / cell / ds / SUB / "results"
    cache = CandidateCache.load(base / "cache" / "candidates_test.npz")
    gold = json.loads((base / "cache" / "gold_test.json").read_text())
    gate = json.loads((base / "cache" / "gate_scores_test.json").read_text())
    alpha0 = np.array([gate[q] for q in cache.qids], dtype=np.float64)

    rk_hyp = rerank(cache, 1.0, scheme="zscore", candidate_source="C_H", k=10)
    rk_euc = rerank(cache, 0.0, scheme="zscore", candidate_source="C_E", k=10)
    m_hyp = metric_vectors(cache, gold, rk_hyp)
    m_euc = metric_vectors(cache, gold, rk_euc)

    # the two hard branches and the soft system must reproduce the shipped
    # pipeline exactly at p = 0
    ref_h = pd.read_csv(ref / "per_query_hyem_no_gate.csv").set_index("qid").loc[cache.qids]
    ref_e = pd.read_csv(ref / "per_query_euclid_text.csv").set_index("qid").loc[cache.qids]
    ref_s = pd.read_csv(ref / "per_query_hyem_soft.csv").set_index("qid").loc[cache.qids]
    assert np.abs(m_hyp["mrr"] - ref_h["rr"].values).max() < 1e-9, f"{cell}: hyperbolic drift"
    assert np.abs(m_euc["mrr"] - ref_e["rr"].values).max() < 1e-9, f"{cell}: euclidean drift"
    m_soft0 = metric_vectors(cache, gold, rerank(cache, alpha0, scheme="zscore",
                                                 candidate_source="C_H|C_E", k=10))
    assert np.abs(m_soft0["mrr"] - ref_s["rr"].values).max() < 1e-9, f"{cell}: soft drift"

    return dict(cell=cell, cache=cache, gold=gold, alpha0=alpha0,
                m_hyp=m_hyp, m_euc=m_euc, qt=np.asarray(cache.qtypes))


def run_cell(C, scheme: str):
    """(system, p) -> {metric: (n_seed, n_q)} per-query metric vectors."""
    cache, gold, alpha0 = C["cache"], C["gold"], C["alpha0"]
    route0 = alpha0 >= 0.5                       # True -> hyperbolic
    cell = {}
    for p in PS:
        seeds = [FLIP_SEEDS[0]] if p == 0.0 else FLIP_SEEDS
        acc = {"hard": {m: [] for m in METRICS}, "soft": {m: [] for m in METRICS}}
        for s in seeds:
            rng = np.random.default_rng(1000 * s + int(round(p * 100)))
            flip = rng.random(len(cache)) < p
            route = np.logical_xor(route0, flip)
            for m in METRICS:
                acc["hard"][m].append(np.where(route, C["m_hyp"][m], C["m_euc"][m]))
            a = np.where(flip, 1.0 - alpha0, alpha0)
            ms = metric_vectors(cache, gold,
                                rerank(cache, a, scheme=scheme,
                                       candidate_source="C_H|C_E", k=10))
            for m in METRICS:
                acc["soft"][m].append(ms[m])
        for syst in ("hard", "soft"):
            cell[(syst, p)] = {m: np.stack(acc[syst][m]) for m in METRICS}
    return cell


def alpha_star(C):
    """Empirical best fixed alpha per family on the pooled candidates."""
    rows = []
    cache, gold, qt = C["cache"], C["gold"], C["qt"]
    curves = {}
    for a in ALPHA_GRID:
        curves[a] = metric_vectors(cache, gold,
                                   rerank(cache, a, scheme="zscore",
                                          candidate_source="C_H|C_E", k=10))
    for fam in FAMILIES:
        mask = qt == fam
        for metric in METRICS:
            vals = {a: curves[a][metric][mask].mean() for a in ALPHA_GRID}
            best = max(vals, key=vals.get)
            rows.append({"family": fam, "metric": metric, "n": int(mask.sum()),
                         "alpha_star": best, "score_at_alpha_star": float(vals[best]),
                         "gate_alpha_mean": float(C["alpha0"][mask].mean()),
                         "gate_frac_ge_half": float((C["alpha0"][mask] >= 0.5).mean()),
                         **{f"a{a:.1f}": float(vals[a]) for a in ALPHA_GRID}})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gflip_root", default="data_R1/gflip256")
    ap.add_argument("--geomctl_root", default="data_R1/geomctl")
    ap.add_argument("--report_dir", default="../reports/phase2")
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--scheme", default="zscore")
    args = ap.parse_args()

    rep = Path(args.report_dir)
    rep.mkdir(parents=True, exist_ok=True)
    gflip_root, geomctl_root = Path(args.gflip_root), Path(args.geomctl_root)

    rows, cmp_rows, alpha_rows = [], [], []
    per_query_delta = {}          # (geom, ds, p, metric) -> per-query soft - hard
    qid_of = {}

    for ds in DATASETS:
        for geom in GEOMS:
            C = load_cell(gflip_root, geomctl_root, geom, ds, args.dim)
            print(f"[flip] {C['cell']}  n_q={len(C['cache'])}")
            qid_of[(geom, ds)] = list(C["cache"].qids)
            for r in alpha_star(C):
                alpha_rows.append({"geometry": geom, "dataset": ds, **r})

            cell = run_cell(C, args.scheme)
            qt = C["qt"]

            # raw per-query arrays, so retention CIs and any post-hoc paired
            # test can be recomputed without re-running the reranker
            dump = {f"{syst}|{p}|{m}": cell[(syst, p)][m]
                    for (syst, p) in cell for m in METRICS}
            dpath = gflip_root / "arrays" / f"{C['cell']}.npz"
            dpath.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dpath, qtypes=np.array(C["qt"], dtype=object),
                                qids=np.array(qid_of[(geom, ds)], dtype=object),
                                alpha0=C["alpha0"], **dump)

            for fam in FAMILIES:
                mask = qt == fam
                n = int(mask.sum())
                for metric in METRICS:
                    base_mean = {s: cell[(s, 0.0)][metric][:, mask].mean()
                                 for s in ("hard", "soft")}
                    pvals, recs = [], []
                    for p in PS:
                        for syst in ("hard", "soft"):
                            A = cell[(syst, p)][metric][:, mask]      # (n_seed, n_q)
                            per_seed = A.mean(axis=1)
                            # one row per flip seed
                            for si, s in enumerate(FLIP_SEEDS[:A.shape[0]]):
                                e = bootstrap_ci(A[si], n_boot=N_BOOT, seed=SEED)
                                rows.append({
                                    "geometry": geom, "dataset": ds, "system": syst,
                                    "p": p, "flip_seed": s, "family": fam,
                                    "metric": metric, "n": n, "n_seed": A.shape[0],
                                    "mean": float(A[si].mean()), "lo": e.lo, "hi": e.hi,
                                    "seed_std": float("nan"),
                                    "retention": float(A[si].mean() / base_mean[syst])
                                    if base_mean[syst] > 0 else float("nan"),
                                })
                            # seed-averaged aggregate row (flip_seed = -1)
                            per_query = A.mean(axis=0)
                            e = bootstrap_ci(per_query, n_boot=N_BOOT, seed=SEED)
                            rows.append({
                                "geometry": geom, "dataset": ds, "system": syst,
                                "p": p, "flip_seed": -1, "family": fam,
                                "metric": metric, "n": n, "n_seed": A.shape[0],
                                "mean": float(per_seed.mean()), "lo": e.lo, "hi": e.hi,
                                "seed_std": float(per_seed.std(ddof=1)) if A.shape[0] > 1 else 0.0,
                                "retention": float(per_seed.mean() / base_mean[syst])
                                if base_mean[syst] > 0 else float("nan"),
                            })
                        a = cell[("soft", p)][metric][:, mask].mean(axis=0)
                        b = cell[("hard", p)][metric][:, mask].mean(axis=0)
                        d = paired_bootstrap_diff(a, b, n_boot=N_BOOT, seed=SEED)
                        _, pv, nz = wilcoxon_signed_rank(a, b)
                        recs.append({"geometry": geom, "dataset": ds, "p": p,
                                     "family": fam, "metric": metric, "n": n,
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

            # keep per-query soft - hard for the geometry-paired test
            for p in PS:
                for metric in METRICS:
                    per_query_delta[(geom, ds, p, metric)] = (
                        cell[("soft", p)][metric].mean(axis=0)
                        - cell[("hard", p)][metric].mean(axis=0))

    # ---- geometry independence: paired (soft-hard)_lorentz - (soft-hard)_twin
    geo_rows = []
    for ds in DATASETS:
        assert qid_of[("lorentz", ds)] == qid_of[("euclidean", ds)], f"{ds}: qid misalignment"
        qt = np.asarray(pd.Series(qid_of[("lorentz", ds)]).map(
            lambda q: q.split(":")[0]).tolist())
        for fam in FAMILIES:
            mask = qt == fam
            n = int(mask.sum())
            for metric in METRICS:
                pvals, recs = [], []
                for p in PS:
                    L = per_query_delta[("lorentz", ds, p, metric)][mask]
                    E = per_query_delta[("euclidean", ds, p, metric)][mask]
                    d = paired_bootstrap_diff(L, E, n_boot=N_BOOT, seed=SEED)
                    _, pv, nz = wilcoxon_signed_rank(L, E)
                    recs.append({"dataset": ds, "p": p, "family": fam, "metric": metric,
                                 "n": n,
                                 "delta_lorentz": float(L.mean()),
                                 "delta_euclidean": float(E.mean()),
                                 "lorentz_minus_twin": d.mean,
                                 "diff_lo": d.lo, "diff_hi": d.hi,
                                 "wilcoxon_p": pv, "n_nonzero": nz})
                    pvals.append(pv)
                hc = holm_correction(pvals)
                for r, padj, rej in zip(recs, hc["p_adjusted"], hc["reject"]):
                    r["p_holm"] = float(padj)
                    r["reject_holm"] = bool(rej)
                    r["holm_family_size"] = hc["n_tests"]
                geo_rows.extend(recs)

    pd.DataFrame(rows).to_csv(rep / "gate_flip_d256.csv", index=False)
    pd.DataFrame(cmp_rows).to_csv(rep / "gate_flip_d256_soft_vs_hard.csv", index=False)
    pd.DataFrame(geo_rows).to_csv(rep / "gate_flip_d256_geometry_diff.csv", index=False)
    pd.DataFrame(alpha_rows).to_csv(rep / "gate_flip_d256_alpha_star.csv", index=False)
    print(f"[done] {len(rows)} tidy rows -> {rep/'gate_flip_d256.csv'}")


if __name__ == "__main__":
    main()
