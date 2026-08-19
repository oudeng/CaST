#!/usr/bin/env python
"""T2.5.1a/c -- oracle and feasible stratum-aware routing, end to end.

Five systems, all produced by re-ranking the SAME cached pool C = C_E u C_H with
a different per-query mixing weight, so no comparison can be contaminated by a
difference in candidate generation:

  euclid_text     alpha_i = 0                          plain text index
  quam_soft       alpha_i = gate_i                     QuAM as shipped (unrouted)
  oracle_hard     alpha_i = gate_i * 1[true stratum == L-zero]      ATTAINABLE CEILING
  feasible_hard   alpha_i = gate_i * 1[p_i >= tau]     router, threshold switch
  feasible_soft   alpha_i = gate_i * p_i**gamma        router probability as a
                                                       second mixing weight

alpha=0 and alpha=gate reproduce the on-disk `per_query_euclid_text.csv` and
`per_query_hyem_soft.csv` exactly (0/1942 mismatches on every metric, HPO
inductive d256 s0); the check is repeated for every cell and reported.

tau and gamma are chosen on the VAL split by end-to-end Q-H Parent Hits@10 gain
over `euclid_text`, then frozen and applied to test. Nothing on the test split
influences any parameter.

Writes reports/phase2_5/routing_stratum.csv (tidy long) and
data_R1/routing/decisions/<cell>_test.csv (per-query routing decisions).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t251_common import (DATASETS, DIMS, GEOMETRY, PROTOCOLS, REPO, ROUT, SEEDS,
                         answerable_qids, cell_name, load_split, run_dir)

from hyem.eval.candidates import CandidateCache, rerank
from hyem.eval.stats import (bootstrap_ci, holm_correction, paired_bootstrap_diff,
                             wilcoxon_signed_rank)

OUT = Path("CAST_ROOT/reports/phase2_5")
# alpha_const is the control that decides whether any measured gain is really
# about ROUTING: it uses one constant mixing weight tuned on val for every
# query, so it knows nothing about strata. feasible_* minus alpha_const is the
# part of the gain that the query-time stratum judgement actually contributes.
SYSTEMS = ["euclid_text", "quam_soft", "alpha_const",
           "oracle_hard", "oracle_two_level",
           "feasible_hard", "feasible_two_level", "feasible_soft", "feasible_linear"]
CONTRAST_SYSTEMS = [s for s in SYSTEMS if s != "euclid_text"]
METRICS = ["QH_parent_hits5", "QH_parent_hits10", "QH_parent_mrr", "QH_anc_f1_macro"]
MCOL = {"QH_parent_hits5": "hits5", "QH_parent_hits10": "hits10",
        "QH_parent_mrr": "rr", "QH_anc_f1_macro": "anc_f1"}
PRIMARY = "QH_parent_hits10"
GAMMA_GRID = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
ALPHA_GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.0]
ANC_K = 50           # ranked lists are truncated to 10 upstream, as in R0
TOPK = 10


# --------------------------------------------------------------------------- #
def records(cache: CandidateCache, side: dict, alpha) -> pd.DataFrame:
    """Per-query metrics for one alpha vector. Same definitions as R0's
    `hyem.eval.metrics.per_query_record`, plus the ancestor tp/fp/fn that a
    micro-averaged F1 needs."""
    ranked = rerank(cache, alpha, scheme="zscore", k=TOPK)
    rows = []
    for qid, r in zip(cache.qids, ranked):
        s = side[qid]
        gt, anc = set(s["pos"]), set(s["anc"])
        rr = 0.0
        for i, x in enumerate(r):
            if x in gt:
                rr = 1.0 / (i + 1)
                break
        pred = set(r[:ANC_K])
        tp = len(pred & anc); fp = len(pred - anc); fn = len(anc - pred)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        rows.append({"qid": qid, "rr": rr,
                     "hits1": float(rr == 1.0),
                     "hits5": float(rr >= 1 / 5), "hits10": float(rr >= 1 / 10),
                     "anc_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                     "anc_tp": tp, "anc_fp": fp, "anc_fn": fn})
    return pd.DataFrame(rows).set_index("qid")


def micro_f1(df: pd.DataFrame) -> float:
    tp, fp, fn = df["anc_tp"].sum(), df["anc_fp"].sum(), df["anc_fn"].sum()
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def micro_f1_paired_ci(a: pd.DataFrame, b: pd.DataFrame, n_boot=2000, seed=12345):
    """Paired percentile bootstrap for the difference of two micro F1s."""
    n = len(a)
    rng = np.random.default_rng(seed)
    A = a[["anc_tp", "anc_fp", "anc_fn"]].values.astype(float)
    B = b[["anc_tp", "anc_fp", "anc_fn"]].values.astype(float)

    def f1(M):
        tp, fp, fn = M.sum(axis=0)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        return 2 * p * r / (p + r) if p + r else 0.0

    d = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        d[i] = f1(A[idx]) - f1(B[idx])
    return f1(A) - f1(B), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def block_bootstrap(vecs: dict, n_boot: int = 10000, seed: int = 12345,
                    chunk: int = 100) -> dict:
    """Bootstrap means for several systems on ONE resample of the same queries.

    `hyem.eval.stats.bootstrap_ci` draws a fresh index matrix per call. Nine
    systems plus eight paired differences would therefore draw seventeen
    independent matrices over the same query set, which is both ~3x slower and
    statistically worse: the paired difference should be resampled jointly with
    its two terms. Here one index matrix per block serves every system, so the
    marginal CIs and the paired difference CIs come from common random numbers,
    exactly as `paired_bootstrap_diff` intends. Percentile method, same alpha,
    same default seed as Phase 2, so intervals remain comparable.
    """
    keys = list(vecs)
    M = np.stack([np.asarray(vecs[k], dtype=np.float64) for k in keys])   # (S, n)
    S, n = M.shape
    rng = np.random.default_rng(seed)
    out = np.empty((S, n_boot))
    for s in range(0, n_boot, chunk):
        m = min(chunk, n_boot - s)
        idx = rng.integers(0, n, size=(m, n))
        out[:, s:s + m] = M[:, idx].mean(axis=2)
    return {"keys": keys, "point": M.mean(axis=1), "boot": out, "n": n}


def bb_ci(bb, k, alpha=0.05):
    i = bb["keys"].index(k)
    lo, hi = np.percentile(bb["boot"][i], [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(bb["point"][i]), float(lo), float(hi)


def bb_diff(bb, a, b, alpha=0.05):
    ia, ib = bb["keys"].index(a), bb["keys"].index(b)
    d = bb["boot"][ia] - bb["boot"][ib]
    lo, hi = np.percentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(bb["point"][ia] - bb["point"][ib]), float(lo), float(hi)


# --------------------------------------------------------------------------- #
def load_cell(ds, geom, proto, dim, seed, split):
    cell = cell_name(ds, geom, proto, dim, seed)
    npz = ROUT / "cache" / f"{cell}_{split}.npz"
    if not npz.exists():
        return None
    cache = CandidateCache.load(npz)
    side = json.loads((ROUT / "cache" / f"{cell}_{split}_side.json").read_text())
    return cache, side


def alphas_for(cache, side, layer_of, p, H: dict):
    """The per-query mixing weight of every system, from frozen val-chosen H."""
    gate = np.array([side[q]["gate"] for q in cache.qids])
    lz = np.array([1.0 if layer_of.get(q) == "L-zero" else 0.0 for q in cache.qids])
    pv = np.array([p.get(q, 0.0) for q in cache.qids])
    on = (pv >= H["tau_2l"]).astype(float)
    return {
        "euclid_text": np.zeros_like(gate),
        "quam_soft": gate,
        "alpha_const": np.full_like(gate, H["alpha_c"]),
        "oracle_hard": gate * lz,
        "oracle_two_level": H["o_lo"] + (H["o_hi"] - H["o_lo"]) * lz,
        "feasible_hard": gate * (pv >= H["tau"]).astype(float),
        "feasible_two_level": H["f_lo"] + (H["f_hi"] - H["f_lo"]) * on,
        "feasible_soft": gate * np.power(np.clip(pv, 0, 1), H["gamma"]),
        "feasible_linear": H["l_lo"] + (H["l_hi"] - H["l_lo"]) * np.clip(pv, 0, 1),
    }, gate, lz, pv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--protocols", nargs="*", default=PROTOCOLS)
    ap.add_argument("--dims", nargs="*", type=int, default=DIMS)
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--geometry", default=GEOMETRY)
    ap.add_argument("--model", default="p_logreg", choices=["p_logreg", "p_mlp"])
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--tag", default="")
    ap.add_argument("--skip_cells", action="store_true",
                    help="reuse data_R1/routing/pq_store*.pkl and only re-aggregate")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    (ROUT / "decisions").mkdir(parents=True, exist_ok=True)
    rows, PQ, SEL, REPRO = [], {}, [], []

    for ds in (args.datasets if not args.skip_cells else []):
        for proto in args.protocols:
            for seed in args.seeds:
                pf = ROUT / "disc" / f"p_{ds}_{proto}_s{seed}.csv"
                if not pf.exists():
                    print(f"[skip] no discriminator for {ds} {proto} s{seed}")
                    continue
                P = pd.read_csv(pf)
                lay_all = dict(zip(P["qid"], P["layer_adaptive"]))
                lay_def = dict(zip(P["qid"], P["layer_default"]))
                p_map = dict(zip(P["qid"], P[args.model]))

                for dim in args.dims:
                    got = load_cell(ds, args.geometry, proto, dim, seed, "val")
                    if got is None:
                        print(f"[skip] no val cache {ds} {proto} d{dim} s{seed}")
                        continue
                    cva, sva = got
                    got = load_cell(ds, args.geometry, proto, dim, seed, "test")
                    if got is None:
                        continue
                    cte, ste = got

                    run = run_dir(ds, args.geometry, proto, dim, seed)
                    ans_va = answerable_qids(run, load_split(run, "val", with_emb=False))
                    ans_te = answerable_qids(run, load_split(run, "test", with_emb=False))

                    # ==== hyperparameter selection, VAL SPLIT ONLY ============
                    # Everything below is chosen by end-to-end Q-H Parent Hits@10
                    # gain over `euclid_text` on the val split and then frozen.
                    gate_va = np.array([sva[q]["gate"] for q in cva.qids])
                    pv_va = np.array([p_map.get(q, 0.0) for q in cva.qids])
                    lz_va = np.array([1.0 if lay_all.get(q) == "L-zero" else 0.0
                                      for q in cva.qids])
                    col = MCOL[PRIMARY]
                    sel = np.array([q in ans_va for q in cva.qids])
                    qsel = [q for q in cva.qids if q in ans_va]

                    def m(alpha):
                        return records(cva, sva, alpha).loc[qsel, col].values

                    b = m(np.zeros_like(gate_va))
                    s_gate = m(gate_va)
                    # per-query metric at each constant alpha: every TWO-LEVEL
                    # system is a per-query pick between two of these vectors,
                    # so its whole grid search costs no further re-ranking.
                    V = {a: m(float(a)) for a in ALPHA_GRID}
                    psel, lzsel = pv_va[sel], lz_va[sel] > 0

                    taus = np.unique(np.concatenate([np.quantile(pv_va, np.linspace(0, 1, 201)),
                                                     [0.5, 1.01]]))
                    g_hard = np.array([np.mean(np.where(psel >= t, s_gate, b) - b) for t in taus])
                    tau = float(taus[int(np.argmax(g_hard))])

                    ac_gain = [float((V[a] - b).mean()) for a in ALPHA_GRID]
                    alpha_c = float(ALPHA_GRID[int(np.argmax(ac_gain))])

                    best = (-np.inf, 0.0, 0.0, 1.01)
                    for lo in ALPHA_GRID:
                        for hi in ALPHA_GRID:
                            if hi < lo:
                                continue
                            vlo, vhi = V[lo], V[hi]
                            g = np.array([np.mean(np.where(psel >= t, vhi, vlo) - b) for t in taus])
                            j = int(np.argmax(g))
                            if g[j] > best[0]:
                                best = (float(g[j]), float(lo), float(hi), float(taus[j]))
                    _, f_lo, f_hi, tau_2l = best

                    besto = (-np.inf, 0.0, 0.0)
                    for lo in ALPHA_GRID:
                        for hi in ALPHA_GRID:
                            if hi < lo:
                                continue
                            g = float(np.mean(np.where(lzsel, V[hi], V[lo]) - b))
                            if g > besto[0]:
                                besto = (g, float(lo), float(hi))
                    _, o_lo, o_hi = besto

                    gam_gain = [float((m(gate_va * np.power(np.clip(pv_va, 0, 1), g)) - b).mean())
                                for g in GAMMA_GRID]
                    gamma = float(GAMMA_GRID[int(np.argmax(gam_gain))])

                    # linear interpolation alpha = lo + (hi-lo)*p : coordinate search
                    lin = [(float((m(np.clip(pv_va, 0, 1) * h) - b).mean()), 0.0, float(h))
                           for h in ALPHA_GRID if h > 0]
                    _, _, l_hi = max(lin)
                    lin2 = [(float((m(lo + (l_hi - lo) * np.clip(pv_va, 0, 1)) - b).mean()),
                             float(lo), l_hi) for lo in ALPHA_GRID if lo <= l_hi]
                    v_lin, l_lo, l_hi = max(lin2)

                    H = {"tau": tau, "alpha_c": alpha_c, "gamma": gamma,
                         "f_lo": f_lo, "f_hi": f_hi, "tau_2l": tau_2l,
                         "o_lo": o_lo, "o_hi": o_hi, "l_lo": l_lo, "l_hi": l_hi}

                    SEL.append({"dataset": ds, "protocol": proto, "dim": dim, "seed": seed,
                                **H,
                                "val_gain_quam_soft": float((s_gate - b).mean()),
                                "val_gain_alpha_const": float(max(ac_gain)),
                                "val_gain_feasible_hard": float(g_hard.max()),
                                "val_gain_feasible_two_level": float(best[0]),
                                "val_gain_oracle_two_level": float(besto[0]),
                                "val_gain_feasible_soft": float(max(gam_gain)),
                                "val_gain_feasible_linear": float(v_lin),
                                "val_routed_share": float((psel >= tau).mean()),
                                "val_routed_share_2l": float((psel >= tau_2l).mean()),
                                "alpha_grid": ";".join(f"{a:g}" for a in ALPHA_GRID),
                                "alpha_grid_gain": ";".join(f"{v:+.4f}" for v in ac_gain),
                                "gamma_grid_gain": ";".join(f"{v:+.4f}" for v in gam_gain)})

                    # ---- test ------------------------------------------------
                    A, gate, lz, pv = alphas_for(cte, ste, lay_all, p_map, H)
                    recs = {k: records(cte, ste, a) for k, a in A.items()}

                    # reproduction check against the on-disk R0/R1 results
                    for sysname, disk in (("euclid_text", "euclid_text"),
                                          ("quam_soft", "hyem_soft")):
                        f = run / "results" / f"per_query_{disk}.csv"
                        if f.exists():
                            dd = pd.read_csv(f)
                            dd = dd[dd["type"] == "QH"].set_index("qid")
                            idx = [q for q in recs[sysname].index if q in dd.index]
                            mm = int(sum(int((np.abs(recs[sysname].loc[idx, c].values
                                                     - dd.loc[idx, c].values) > 1e-9).sum())
                                         for c in ("rr", "hits5", "hits10")))
                            REPRO.append({"cell": cell_name(ds, args.geometry, proto, dim, seed),
                                          "system": sysname, "n": len(idx), "n_mismatch": mm})

                    # per-query decision dump
                    dec = pd.DataFrame({
                        "qid": cte.qids, "layer_adaptive": [lay_all.get(q) for q in cte.qids],
                        "layer_default": [lay_def.get(q) for q in cte.qids],
                        "y_lzero": lz, "p_router": pv, "gate": gate,
                        **{f"H_{k}": v for k, v in H.items()},
                        "route_on_hard": (pv >= H["tau"]).astype(int),
                        "route_on_two_level": (pv >= H["tau_2l"]).astype(int),
                        "alpha_feasible_soft": A["feasible_soft"],
                        "alpha_feasible_linear": A["feasible_linear"],
                        "answerable": [int(q in ans_te) for q in cte.qids],
                    })
                    for k in SYSTEMS:
                        dec[f"hits10_{k}"] = recs[k].loc[cte.qids, "hits10"].values
                        dec[f"rr_{k}"] = recs[k].loc[cte.qids, "rr"].values
                    dec.to_csv(ROUT / "decisions" /
                               f"{cell_name(ds, args.geometry, proto, dim, seed)}_test.csv",
                               index=False)

                    PQ[(ds, proto, dim, seed)] = {
                        "recs": recs, "qids": list(cte.qids), "layer": lay_all,
                        "layer_default": lay_def, "answerable": ans_te,
                        "p": pv, "H": H, "tau": H["tau"], "gamma": H["gamma"], "lz": lz,
                    }
                    print(f"[ok  ] {ds} {proto} d{dim} s{seed}: "
                          f"a_c={H['alpha_c']:g} tau={H['tau']:.3f} 2l=({f_lo:g},{f_hi:g},{tau_2l:.3f}) "
                          f"lin=({l_lo:g},{l_hi:g}) gamma={H['gamma']:g}"
                          f"| test hits10 " +
                          " ".join(f"{k}={recs[k].loc[[q for q in cte.qids if q in ans_te], 'hits10'].mean():.4f}"
                                   for k in SYSTEMS))

    import pickle
    if args.skip_cells:
        PQ = pickle.load(open(ROUT / f"pq_store{args.tag}.pkl", "rb"))
        print(f"[load ] pq_store{args.tag}.pkl  {len(PQ)} cells (aggregation only)")
    else:
        pd.DataFrame(SEL).to_csv(OUT / f"routing_selection{args.tag}.csv", index=False)
        rep = pd.DataFrame(REPRO)
        rep.to_csv(OUT / f"routing_reproduction_check{args.tag}.csv", index=False)
        print(f"[repro] total mismatches vs on-disk results: {int(rep['n_mismatch'].sum())} "
              f"over {int(rep['n'].sum())} query-system pairs")
        with open(ROUT / f"pq_store{args.tag}.pkl", "wb") as f:
            pickle.dump({k: {"recs": {s: v["recs"][s] for s in SYSTEMS}, "qids": v["qids"],
                             "layer": v["layer"], "answerable": v["answerable"],
                             "p": v["p"], "tau": v["tau"], "gamma": v["gamma"]}
                         for k, v in PQ.items()}, f)
        print(f"[write] {ROUT / f'pq_store{args.tag}.pkl'}")

    # ===================== aggregation ====================================== #
    def vec(key, sysname, col, qset, layer=None):
        d = PQ[key]
        idx = [q for q in d["qids"] if q in d["recs"][sysname].index]
        if qset == "inductive_eval":
            idx = [q for q in idx if q in d["answerable"]]
        if layer:
            idx = [q for q in idx if d["layer"].get(q) == layer]
        return d["recs"][sysname].loc[idx], idx

    keys = sorted(PQ.keys())
    for qset in ("inductive_eval", "all_qh"):
        for (ds, proto, dim) in sorted({(k[0], k[1], k[2]) for k in keys}):
            seedlist = sorted(k[3] for k in keys if k[:3] == (ds, proto, dim))
            # `all_qh` is the continuity view only, so it is reported pooled;
            # the primary query set gets the full per-seed treatment that the
            # per-seed paired testing requirement asks for.
            groups = ([[s] for s in seedlist] + [seedlist] if qset == "inductive_eval"
                      else [seedlist])
            for sgrp in groups:
                sname = sgrp[0] if len(sgrp) == 1 else "pooled"
                # stratum shares
                if len(sgrp) > 1:
                    allq = []
                    for s in sgrp:
                        d = PQ[(ds, proto, dim, s)]
                        idx = [q for q in d["qids"]
                               if (qset == "all_qh" or q in d["answerable"])]
                        allq += [d["layer"].get(q) for q in idx]
                    n = len(allq)
                    for L in ("L-sub", "L-part", "L-zero"):
                        c = sum(1 for x in allq if x == L)
                        e = bootstrap_ci(np.array([1.0 if x == L else 0.0 for x in allq]))
                        rows.append({"section": "share", "dataset": ds, "protocol": proto,
                                     "dim": dim, "seed": sname, "query_set": qset,
                                     "layer": L, "metric": "stratum_share", "n": n,
                                     "n_layer": c, "mean": e.mean, "lo": e.lo, "hi": e.hi})

                for metric in METRICS:
                    col = MCOL[metric]
                    # strata are only broken out for the primary metric; every
                    # other metric is reported on the whole Q-H set, which keeps
                    # the bootstrap budget finite without losing any claim.
                    lays = (None, "L-zero", "L-part", "L-sub") if metric == PRIMARY else (None,)
                    for lay in lays:
                        va = {}
                        for sysname in SYSTEMS:
                            parts = []
                            for s in sgrp:
                                k = (ds, proto, dim, s)
                                if k not in PQ:
                                    continue
                                dfi, idx = vec(k, sysname, col, qset, lay)
                                parts.append(dfi[col].values)
                            if parts:
                                va[sysname] = np.concatenate(parts)
                        if not va:
                            continue
                        bb = block_bootstrap(va, n_boot=args.n_boot)
                        for sysname in va:
                            m, lo, hi = bb_ci(bb, sysname)
                            rows.append({"section": "system", "dataset": ds, "protocol": proto,
                                         "dim": dim, "seed": sname, "query_set": qset,
                                         "layer": lay or "all", "metric": metric,
                                         "system": sysname, "n": bb["n"], "mean": m,
                                         "lo": lo, "hi": hi})
                        base = va["euclid_text"]
                        for sysname in CONTRAST_SYSTEMS:
                            if sysname not in va:
                                continue
                            dm, dlo, dhi = bb_diff(bb, sysname, "euclid_text")
                            st, p, nz = wilcoxon_signed_rank(va[sysname], base)
                            rows.append({"section": "contrast", "dataset": ds, "protocol": proto,
                                         "dim": dim, "seed": sname, "query_set": qset,
                                         "layer": lay or "all", "metric": metric,
                                         "system": f"{sysname}-euclid_text", "n": len(base),
                                         "mean_a": float(va[sysname].mean()),
                                         "mean_b": float(base.mean()),
                                         "diff_mean": dm, "diff_lo": dlo, "diff_hi": dhi,
                                         "p_value": p, "wilcoxon_stat": st, "n_nonzero": nz})
                        # the routing question proper: does the stratum judgement
                        # add anything over one val-tuned constant mixing weight?
                        for sysname in CONTRAST_SYSTEMS:
                            if sysname in ("alpha_const",) or sysname not in va:
                                continue
                            dm, dlo, dhi = bb_diff(bb, sysname, "alpha_const")
                            st, p, nz = wilcoxon_signed_rank(va[sysname], va["alpha_const"])
                            rows.append({"section": "contrast_vs_alpha_const", "dataset": ds,
                                         "protocol": proto, "dim": dim, "seed": sname,
                                         "query_set": qset, "layer": lay or "all",
                                         "metric": metric,
                                         "system": f"{sysname}-alpha_const", "n": len(base),
                                         "mean_a": float(va[sysname].mean()),
                                         "mean_b": float(va["alpha_const"].mean()),
                                         "diff_mean": dm, "diff_lo": dlo, "diff_hi": dhi,
                                         "p_value": p, "wilcoxon_stat": st, "n_nonzero": nz})

                    # ---- micro ancestor F1 (ratio of sums; own bootstrap) ----
                    if metric != "QH_anc_f1_macro":
                        continue
                    frames = {}
                    for sysname in SYSTEMS:
                        parts = []
                        for s in sgrp:
                            k = (ds, proto, dim, s)
                            if k not in PQ:
                                continue
                            dfi, _ = vec(k, sysname, col, qset, None)
                            parts.append(dfi)
                        frames[sysname] = pd.concat(parts) if parts else None
                    for sysname in SYSTEMS:
                        rows.append({"section": "system", "dataset": ds, "protocol": proto,
                                     "dim": dim, "seed": sname, "query_set": qset,
                                     "layer": "all", "metric": "QH_anc_f1_micro",
                                     "system": sysname, "n": len(frames[sysname]),
                                     "mean": micro_f1(frames[sysname])})
                    for sysname in CONTRAST_SYSTEMS:
                        dm, lo, hi = micro_f1_paired_ci(frames[sysname], frames["euclid_text"])
                        rows.append({"section": "contrast", "dataset": ds, "protocol": proto,
                                     "dim": dim, "seed": sname, "query_set": qset,
                                     "layer": "all", "metric": "QH_anc_f1_micro",
                                     "system": f"{sysname}-euclid_text",
                                     "n": len(frames[sysname]),
                                     "mean_a": micro_f1(frames[sysname]),
                                     "mean_b": micro_f1(frames["euclid_text"]),
                                     "diff_mean": dm, "diff_lo": lo, "diff_hi": hi})

    df = pd.DataFrame(rows)

    # ---- Holm inside each (section, protocol, dim, query_set, metric, seed) --
    df["p_holm"] = np.nan
    df["reject_holm"] = False
    m = df["section"].isin(["contrast", "contrast_vs_alpha_const"])
    for _, g in df[m].groupby(["section", "protocol", "dim", "query_set", "metric",
                               "seed", "layer"], dropna=False):
        h = holm_correction(g["p_value"].values)
        df.loc[g.index, "p_holm"] = h["p_adjusted"]
        df.loc[g.index, "reject_holm"] = h["reject"]

    # ---- seed-level view (footnote only; a 3-seed Wilcoxon cannot go below 0.25)
    sl = df[(df.section.isin(["contrast", "contrast_vs_alpha_const"]))
            & (df.seed != "pooled") & (df.query_set == "inductive_eval")]
    con = []
    for keys, g in sl.groupby(["section", "dataset", "protocol", "dim", "system",
                               "metric", "layer"]):
        d = g["diff_mean"].values
        con.append({"section": "seedlevel", "subsection": keys[0], "dataset": keys[1],
                    "protocol": keys[2], "dim": keys[3], "system": keys[4],
                    "metric": keys[5], "layer": keys[6], "n_seeds": len(d),
                    "diff_per_seed": ";".join(f"{v:+.4f}" for v in d),
                    "mean": float(d.mean()), "lo": float(d.min()), "hi": float(d.max()),
                    "n_seeds_positive": int((d > 0).sum()),
                    "n_seeds_holm_reject": int(g["reject_holm"].sum()),
                    "wilcoxon_p_floor_over_seeds": 2.0 / 2.0 ** len(d),
                    "note": "underpowered_by_construction"})
    df = pd.concat([df, pd.DataFrame(con)], ignore_index=True)

    df.to_csv(OUT / f"routing_stratum{args.tag}.csv", index=False)
    print(f"[write] routing_stratum{args.tag}.csv  {len(df)} rows")


if __name__ == "__main__":
    main()
