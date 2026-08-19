#!/usr/bin/env python
"""T1.5 (a)+(b): score-alignment schemes and the alpha sweep.

Everything here is a re-ranking of the *cached* candidate pool produced by
scripts/12_rescore_R1.py (test) and scripts/13_build_val_cache_R1.py (val).
No model is retrained and no ANN index is queried.

(a) Four score-alignment schemes are compared: `zscore` (R0's shipped
    behaviour -- per-query standardization, so the effective weighting depends
    on each pool's empirical std), `temp` (fixed temperatures, selected once on
    val and then frozen), `minmax`, and `rrf` (reciprocal rank fusion, which has
    no score-scale parameter at all).

(b) For alpha in {0.0, 0.1, ..., 1.0} the pooled candidates are re-ranked with
    every scheme, and Hits@10 / MRR are reported per query family (Q-E/Q-H/Q-M)
    and, for Q-H, per lexical layer (L-sub / L-part / L-zero), each with a
    bootstrap 95% CI. Every alpha > 0 is compared against alpha = 0 with a
    paired Wilcoxon test, Holm-corrected across the ten non-zero alphas within
    each (config, scheme, group, metric) family.

Outputs (data_R1/alpha/):
    tau_selection.csv     the temperature grid, its criterion and the frozen pick
    alpha_sweep.csv       every sweep point with n and bootstrap CI
    alpha_vs_zero.csv     paired alpha vs alpha=0 comparisons with Holm p
    scheme_comparison.csv per-scheme alpha*, peak value and rrf-vs-temp tests
    gate_alpha.csv        distribution of R0's cached gate scores vs alpha*
"""
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from hyem.eval.candidates import CandidateCache, NORM_SCHEMES, rerank
from hyem.eval.metrics import hits_at_k, reciprocal_rank
from hyem.eval.stats import (bootstrap_ci, holm_correction, paired_bootstrap_diff,
                             wilcoxon_signed_rank)
from hyem.eval.stratify import load_run, stratify_queries

CONFIGS = [("hpo", "5000_seed0"), ("hpo", "20000_seed0"),
           ("do", "5000_seed0"), ("do", "20000_seed0")]
ALPHAS = [round(0.1 * i, 1) for i in range(11)]
FAMILIES = ["QE", "QH", "QM"]
LAYERS = ["L-sub", "L-part", "L-zero"]
METRICS = ["hits10", "mrr"]
TAU_GRID = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]

N_BOOT_SWEEP = 2000      # 4 cfg x 4 schemes x 11 alphas x 6 groups x 2 metrics
N_BOOT_TEST = 10000      # headline paired comparisons
SEED = 12345


# ---------------------------------------------------------------- utilities

def read_cache(path: Path):
    return CandidateCache.load(path)


def score_matrix(cache, gold, alpha, scheme, tau_E=1.0, tau_H=1.0, k=10):
    """Per-query hits@10 and RR for one (alpha, scheme), aligned on cache.qids."""
    ranked = rerank(cache, alpha, scheme=scheme, candidate_source="C_H|C_E",
                    k=k, tau_E=tau_E, tau_H=tau_H)
    h, r = np.empty(len(cache)), np.empty(len(cache))
    for i, (qid, rk) in enumerate(zip(cache.qids, ranked)):
        g = set(gold[qid]["pos"])
        h[i] = hits_at_k(rk, g, k)
        r[i] = reciprocal_rank(rk, g)
    return {"hits10": h, "mrr": r}


def group_masks(cache, layer_of):
    """Boolean masks over cache.qids: three families plus three Q-H layers."""
    qt = np.asarray(cache.qtypes)
    m = {("family", f): (qt == f) for f in FAMILIES}
    lay = np.asarray([layer_of.get(q, "") for q in cache.qids])
    for L in LAYERS:
        m[("layer", L)] = (qt == "QH") & (lay == L)
    return m


# ------------------------------------------------------- (a) temperature tuning

def tune_temperatures(val_cache, val_gold, out_rows, dataset, subset):
    """Grid-search (tau_E, tau_H) on the validation split, once, then freeze.

    Criterion: macro-averaged validation MRR over the three query families,
    maximized over the alpha grid. Averaging over families stops the pick from
    being driven by whichever family happens to be largest; maximizing over
    alpha gives `temp` its best achievable operating point, which is the fair
    comparison against the parameter-free `rrf`.

    Note the identity that makes this well-posed: for `temp`,
        score = (alpha/tau_H) s_H + ((1-alpha)/tau_E) s_E
    so the induced ranking depends on the temperatures only through the ratio
    rho = tau_E/tau_H, which multiplies the odds alpha/(1-alpha). Temperature is
    therefore *not* an independent degree of freedom once alpha is swept -- it
    only reparametrizes the alpha axis. The grid is reported in full so this
    ridge structure is visible rather than asserted.
    """
    qt = np.asarray(val_cache.qtypes)
    fam_masks = {f: (qt == f) for f in FAMILIES}

    best = None
    for tE, tH in product(TAU_GRID, TAU_GRID):
        per_alpha = []
        for a in ALPHAS:
            sc = score_matrix(val_cache, val_gold, a, "temp", tau_E=tE, tau_H=tH)
            macro = float(np.mean([sc["mrr"][fam_masks[f]].mean() for f in FAMILIES]))
            per_alpha.append(macro)
        j = int(np.argmax(per_alpha))
        out_rows.append({"dataset": dataset, "subset": subset, "tau_E": tE, "tau_H": tH,
                         "rho": tE / tH, "best_alpha": ALPHAS[j],
                         "val_macro_mrr": per_alpha[j]})
        key = (per_alpha[j], -(abs(np.log10(tE)) + abs(np.log10(tH))))
        if best is None or key > best[0]:
            best = (key, tE, tH, ALPHAS[j], per_alpha[j])
    return {"tau_E": best[1], "tau_H": best[2], "val_best_alpha": best[3],
            "val_macro_mrr": best[4]}


# ------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescore_dir", default="data_R1/rescore")
    ap.add_argument("--val_dir", default="data_R1/alpha/valcache")
    ap.add_argument("--raw_dir", default="data/processed")
    ap.add_argument("--out_dir", default="data_R1/alpha")
    ap.add_argument("--skip_tau", action="store_true",
                    help="reuse an existing tau_selection.csv instead of re-gridding")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tau_rows, sweep_rows, vs0_rows, scheme_rows, gate_rows = [], [], [], [], []
    frozen_tau = {}

    # ---------- (a) temperatures, tuned on val only -----------------------
    if args.skip_tau and (out / "tau_selection.csv").exists():
        tg = pd.read_csv(out / "tau_selection.csv")
        for (ds, sub), g in tg[tg.selected].groupby(["dataset", "subset"]):
            frozen_tau[(ds, sub)] = (float(g.tau_E.iloc[0]), float(g.tau_H.iloc[0]))
        tau_rows = tg.to_dict("records")
    else:
        for ds, sub in CONFIGS:
            print(f"[tau ] {ds}/{sub}")
            vc = read_cache(Path(args.val_dir) / ds / sub / "candidates_val.npz")
            vg = json.loads((Path(args.val_dir) / ds / sub / "gold_val.json").read_text())
            sel = tune_temperatures(vc, vg, tau_rows, ds, sub)
            frozen_tau[(ds, sub)] = (sel["tau_E"], sel["tau_H"])
            print(f"       selected tau_E={sel['tau_E']} tau_H={sel['tau_H']} "
                  f"(rho={sel['tau_E']/sel['tau_H']:.3g}) "
                  f"val alpha*={sel['val_best_alpha']} macroMRR={sel['val_macro_mrr']:.4f}")
            # label-free reference: match the mean within-pool spread of each score
            sE_sd = float(np.mean([vc.slice(i)[1].std() for i in range(len(vc))]))
            sH_sd = float(np.mean([vc.slice(i)[2].std() for i in range(len(vc))]))
            tau_rows.append({"dataset": ds, "subset": sub, "tau_E": sE_sd, "tau_H": sH_sd,
                             "rho": sE_sd / sH_sd, "best_alpha": np.nan,
                             "val_macro_mrr": np.nan,
                             "note": "reference: mean within-pool std (label-free scale match)"})
        tdf = pd.DataFrame(tau_rows)
        tdf["selected"] = [
            (r.get("note") is None or (isinstance(r.get("note"), float) and np.isnan(r.get("note"))))
            and frozen_tau[(r["dataset"], r["subset"])] == (r["tau_E"], r["tau_H"])
            for r in tau_rows]
        tdf.to_csv(out / "tau_selection.csv", index=False)
        tau_rows = tdf.to_dict("records")

    # ---------- (b) the sweep on test -------------------------------------
    for ds, sub in CONFIGS:
        print(f"[sweep] {ds}/{sub}")
        base = Path(args.rescore_dir) / ds / sub
        cache = read_cache(base / "cache" / "candidates_test.npz")
        gold = json.loads((base / "cache" / "gold_test.json").read_text())
        gate = json.loads((base / "cache" / "gate_scores_test.json").read_text())
        gate_vec = np.array([gate[q] for q in cache.qids], dtype=np.float64)

        run = load_run(Path(args.raw_dir) / ds / sub)
        qtest = [json.loads(l) for l in
                 open(Path(args.raw_dir) / ds / sub / "queries_test.jsonl", encoding="utf-8")]
        qids_test = [l.strip() for l in
                     open(Path(args.raw_dir) / ds / sub / "query_ids_test.txt", encoding="utf-8")
                     if l.strip()]
        for q, qid in zip(qtest, qids_test):
            q["qid"] = qid
        strata = stratify_queries(qtest, run["id2name"], query_type="QH")
        layer_of = {q: s.layer for q, s in strata.items()}
        masks = group_masks(cache, layer_of)

        tE, tH = frozen_tau[(ds, sub)]

        # per-query metric vectors for every (scheme, alpha), kept in memory
        cell = {}
        for scheme in NORM_SCHEMES:
            for a in ALPHAS:
                cell[(scheme, a)] = score_matrix(cache, gold, a, scheme, tau_E=tE, tau_H=tH)
            # the operating point R0 actually ships: per-query alpha = gate score
            cell[(scheme, "gate")] = score_matrix(cache, gold, gate_vec, scheme,
                                                  tau_E=tE, tau_H=tH)

        for scheme in NORM_SCHEMES:
            for (kind, gname), m in masks.items():
                n = int(m.sum())
                if n == 0:
                    continue
                for metric in METRICS:
                    base_v = cell[(scheme, 0.0)][metric][m]
                    pvals, recs = [], []
                    for a in ALPHAS + ["gate"]:
                        v = cell[(scheme, a)][metric][m]
                        est = bootstrap_ci(v, n_boot=N_BOOT_SWEEP, seed=SEED)
                        row = {"dataset": ds, "subset": sub, "scheme": scheme,
                               "alpha": a, "group_kind": kind, "group": gname,
                               "metric": metric, "n": est.n, "mean": est.mean,
                               "lo": est.lo, "hi": est.hi}
                        sweep_rows.append(row)
                        if a == 0.0:
                            continue
                        d = paired_bootstrap_diff(v, base_v, n_boot=N_BOOT_TEST, seed=SEED)
                        _, p, nz = wilcoxon_signed_rank(v, base_v)
                        recs.append({"dataset": ds, "subset": sub, "scheme": scheme,
                                     "alpha": a, "group_kind": kind, "group": gname,
                                     "metric": metric, "n": n,
                                     "mean_alpha": float(v.mean()),
                                     "mean_alpha0": float(base_v.mean()),
                                     "diff_mean": d.mean, "diff_lo": d.lo, "diff_hi": d.hi,
                                     "wilcoxon_p": p, "n_nonzero": nz})
                        pvals.append(p)
                    # Holm across the ten non-zero alphas + the gate point,
                    # within this (config, scheme, group, metric) family
                    hc = holm_correction(pvals)
                    for r, padj, rej in zip(recs, hc["p_adjusted"], hc["reject"]):
                        r["p_holm"] = float(padj)
                        r["reject_holm"] = bool(rej)
                        r["holm_family_size"] = hc["n_tests"]
                    vs0_rows.extend(recs)

        # ---------- scheme comparison: alpha*, peak, rrf vs temp -----------
        for (kind, gname), m in masks.items():
            n = int(m.sum())
            if n == 0:
                continue
            for metric in METRICS:
                peaks = {}
                for scheme in NORM_SCHEMES:
                    means = [cell[(scheme, a)][metric][m].mean() for a in ALPHAS]
                    j = int(np.argmax(means))
                    peaks[scheme] = (ALPHAS[j], cell[(scheme, ALPHAS[j])][metric][m])
                for scheme in NORM_SCHEMES:
                    a_star, v = peaks[scheme]
                    est = bootstrap_ci(v, n_boot=N_BOOT_TEST, seed=SEED)
                    ref_s, ref_v = peaks["temp"]
                    d = paired_bootstrap_diff(v, ref_v, n_boot=N_BOOT_TEST, seed=SEED)
                    _, p, nz = wilcoxon_signed_rank(v, ref_v)
                    scheme_rows.append({
                        "dataset": ds, "subset": sub, "group_kind": kind, "group": gname,
                        "metric": metric, "scheme": scheme, "alpha_star": a_star,
                        "n": n, "peak_mean": est.mean, "peak_lo": est.lo, "peak_hi": est.hi,
                        "temp_alpha_star": ref_s,
                        "diff_vs_temp": d.mean, "diff_lo": d.lo, "diff_hi": d.hi,
                        "wilcoxon_p_vs_temp": p, "n_nonzero": nz,
                        "tau_E": tE, "tau_H": tH})

        # ---------- (b3) what alpha does R0's gate actually produce? -------
        for (kind, gname), m in masks.items():
            n = int(m.sum())
            if n == 0:
                continue
            g = gate_vec[m]
            est = bootstrap_ci(g, n_boot=N_BOOT_TEST, seed=SEED)
            row = {"dataset": ds, "subset": sub, "group_kind": kind, "group": gname,
                   "n": n, "gate_mean": est.mean, "gate_lo": est.lo, "gate_hi": est.hi,
                   "gate_median": float(np.median(g)),
                   "gate_p05": float(np.percentile(g, 5)),
                   "gate_p95": float(np.percentile(g, 95)),
                   "gate_frac_ge_0.5": float((g >= 0.5).mean())}
            for metric in METRICS:
                for scheme in ["zscore"]:
                    means = [cell[(scheme, a)][metric][m].mean() for a in ALPHAS]
                    j = int(np.argmax(means))
                    row[f"alpha_star_{scheme}_{metric}"] = ALPHAS[j]
                    row[f"peak_{scheme}_{metric}"] = float(means[j])
                    row[f"gatepoint_{scheme}_{metric}"] = float(
                        cell[(scheme, "gate")][metric][m].mean())
                    d = paired_bootstrap_diff(cell[(scheme, ALPHAS[j])][metric][m],
                                              cell[(scheme, "gate")][metric][m],
                                              n_boot=N_BOOT_TEST, seed=SEED)
                    _, p, _ = wilcoxon_signed_rank(cell[(scheme, ALPHAS[j])][metric][m],
                                                   cell[(scheme, "gate")][metric][m])
                    row[f"astar_minus_gate_{scheme}_{metric}"] = d.mean
                    row[f"astar_minus_gate_lo_{scheme}_{metric}"] = d.lo
                    row[f"astar_minus_gate_hi_{scheme}_{metric}"] = d.hi
                    row[f"astar_minus_gate_p_{scheme}_{metric}"] = p
            gate_rows.append(row)

    pd.DataFrame(sweep_rows).to_csv(out / "alpha_sweep.csv", index=False)
    pd.DataFrame(vs0_rows).to_csv(out / "alpha_vs_zero.csv", index=False)
    pd.DataFrame(scheme_rows).to_csv(out / "scheme_comparison.csv", index=False)
    pd.DataFrame(gate_rows).to_csv(out / "gate_alpha.csv", index=False)
    print(f"[done] wrote {len(sweep_rows)} sweep rows to {out}")


if __name__ == "__main__":
    main()
