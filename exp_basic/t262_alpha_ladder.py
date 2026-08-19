#!/usr/bin/env python
"""T2.6.2 (alpha sensitivity on test) + T2.6.3 (the full ablation ladder).

Both need the same per-cell objects -- the cached candidate pool, the gate
scores, the router probabilities and the stratum labels -- so they share one
pass over the 5-seed diagonal.

T2.6.2 answers "is the val-chosen alpha a knife edge?". Everything is reported
on TEST: the whole 11-point curve, the width of the near-optimal plateau (the
set of alpha whose test value is within one bootstrap CI half-width of the
peak), and the cost of not tuning at all (fixed alpha = 0.4 vs per-cell
val-tuned). If that cost is negligible the paper can say the weight is a
published constant, which is the strongest possible answer to R1-12.

T2.6.3 puts every rung on one ladder in one metric set:

    euclid_text          alpha = 0
    quam_no_gate         alpha = 1, structure only
    gate                 alpha = the R0 gate output (~0.89), R0's working point
    gate_recalibrated    two levels driven by the R0 GATE score, tuned on val
                         -- isolates "recalibration" from "a better router"
    alpha_const          one val-tuned constant
    feasible_two_level   two levels driven by the new discriminator
    oracle_two_level     two levels driven by the true stratum (ceiling)

Read-only w.r.t. the run trees; writes reports/phase2_6/ only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t251_common import (ADAPTIVE_THRESHOLD, REPO, answerable_qids, layer_maps,
                         load_split, node_meta, stopword_sets)
from t251_routing import bb_ci, bb_diff, block_bootstrap, micro_f1, records
from t255_seeds5_routing import get_cache, get_disc, run_of

from hyem.eval.stats import holm_correction, wilcoxon_signed_rank

OUT = Path("CAST_ROOT/reports/phase2_6")
DATASETS = ["hpo", "do", "go"]
PROTOCOLS = ["inductive", "full"]
SEEDS = [0, 1, 2, 3, 4]
WGRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.0]
ALPHA_PUBLISHED = 0.4          # what T2.5.1's train arm chose in 15/15 cells
LADDER = ["euclid_text", "quam_no_gate", "gate", "gate_recalibrated",
          "alpha_const", "feasible_two_level", "oracle_two_level"]
METRICS = {"QH_parent_hits10": "hits10", "QH_parent_hits5": "hits5",
           "QH_parent_mrr": "rr"}
LAYERS = ["ALL", "L-sub", "L-part", "L-zero"]


def two_level(V, base, driver, levels, taus):
    """Best (lo, hi, tau) for a router score `driver`, maximising mean gain."""
    best = (-np.inf, 0.0, 0.0, taus[-1])
    for lo in levels:
        for hi in levels:
            if hi < lo:
                continue
            g = np.array([np.mean(np.where(driver >= x, V[hi], V[lo]) - base) for x in taus])
            j = int(np.argmax(g))
            if g[j] > best[0]:
                best = (float(g[j]), float(lo), float(hi), float(taus[j]))
    return best[1], best[2], best[3]


def run_cell(ds, proto, s):
    P, dmeta = get_disc(ds, proto, s)
    lay_disc = dict(zip(P["qid"], P["layer_adaptive"]))
    pmap = dict(zip(P["qid"], P["p_logreg"]))

    cva, sva = get_cache(ds, proto, s, s, "val")
    cte, ste = get_cache(ds, proto, s, s, "test")
    run = run_of(ds, proto, s, s)
    ans_va = answerable_qids(run, load_split(run, "val", with_emb=False))
    ans_te = answerable_qids(run, load_split(run, "test", with_emb=False))

    # ---------------- val selection -----------------------------------------
    qsel = [q for q in cva.qids if q in ans_va]
    V = {a: records(cva, sva, float(a)).loc[qsel, "hits10"].values for a in WGRID}
    base = V[0.0]
    alpha_c = float(WGRID[int(np.argmax([float(V[a].mean()) for a in WGRID]))])

    sel = np.array([q in ans_va for q in cva.qids])
    pv = np.array([pmap.get(q, 0.0) for q in cva.qids])[sel]
    gv = np.array([sva[q]["gate"] for q in cva.qids])[sel]
    lzv = np.array([lay_disc.get(q) == "L-zero" for q in cva.qids])[sel]

    tq = lambda x: np.unique(np.concatenate([np.quantile(x, np.linspace(0, 1, 201)),
                                             [x.max() + 1e-6]]))
    f_lo, f_hi, f_tau = two_level(V, base, pv, WGRID, tq(pv))
    g_lo, g_hi, g_tau = two_level(V, base, gv, WGRID, tq(gv))
    o_best = (-np.inf, 0.0, 0.0)
    for lo in WGRID:
        for hi in WGRID:
            if hi < lo:
                continue
            g = float(np.mean(np.where(lzv, V[hi], V[lo]) - base))
            if g > o_best[0]:
                o_best = (g, float(lo), float(hi))
    _, o_lo, o_hi = o_best
    H = {"alpha_c": alpha_c, "f_lo": f_lo, "f_hi": f_hi, "f_tau": f_tau,
         "g_lo": g_lo, "g_hi": g_hi, "g_tau": g_tau, "o_lo": o_lo, "o_hi": o_hi}

    # ---------------- test ---------------------------------------------------
    gate = np.array([ste[q]["gate"] for q in cte.qids])
    pvt = np.array([pmap.get(q, 0.0) for q in cte.qids])
    lzt = np.array([lay_disc.get(q) == "L-zero" for q in cte.qids])
    Rte = {a: records(cte, ste, float(a)) for a in WGRID}
    for a in {alpha_c, f_lo, f_hi, g_lo, g_hi, o_lo, o_hi}:
        Rte.setdefault(a, records(cte, ste, float(a)))
    Rg = records(cte, ste, gate)

    def pick(hi, lo, mask):
        out = Rte[lo].copy()
        out.loc[np.asarray(mask), :] = Rte[hi].loc[np.asarray(mask), :].values
        return out

    recs = {
        "euclid_text": Rte[0.0], "quam_no_gate": Rte[1.0], "gate": Rg,
        "gate_recalibrated": pick(g_hi, g_lo, gate >= g_tau),
        "alpha_const": Rte[alpha_c],
        "feasible_two_level": pick(f_hi, f_lo, pvt >= f_tau),
        "oracle_two_level": pick(o_hi, o_lo, lzt),
    }

    nm = node_meta(run)
    sws = stopword_sets(nm["id2name"], ADAPTIVE_THRESHOLD)
    items = [q for q in load_split(run, "test", with_emb=False) if q["type"] == "QH"]
    lay = layer_maps(run, items, nm["id2name"], sws)["adaptive"]

    return {"recs": recs, "curve": {a: Rte[a] for a in WGRID}, "qids": list(cte.qids),
            "layer": lay, "answerable": ans_te, "H": H, "auc": dmeta["auc"]["test"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--protocols", nargs="*", default=PROTOCOLS)
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    STORE, SEL = {}, []
    for ds in args.datasets:
        for proto in args.protocols:
            for s in args.seeds:
                if not run_of(ds, proto, s, s).exists():
                    continue
                r = run_cell(ds, proto, s)
                STORE[(ds, proto, s)] = r
                idx = [q for q in r["qids"] if q in r["answerable"]]
                m = {k: float(r["recs"][k].loc[idx, "hits10"].mean()) for k in LADDER}
                SEL.append({"dataset": ds, "protocol": proto, "seed": s, **r["H"],
                            "auc_test": r["auc"], "n_eval": len(idx),
                            **{f"test_{k}": m[k] for k in LADDER}})
                print(f"[cell ] {ds} {proto} s{s} a*={r['H']['alpha_c']:g} " +
                      " ".join(f"{k}={m[k]:.4f}" for k in LADDER))
    pd.DataFrame(SEL).to_csv(OUT / f"ladder_selection{args.tag}.csv", index=False)

    # ------------------- T2.6.3 ladder --------------------------------------
    rows = []
    RUNGS = list(zip(LADDER[:-1], LADDER[1:]))          # each rung vs the one below
    for qset in ("inductive_eval", "all_qh"):
        for ds in args.datasets:
            for proto in args.protocols:
                ks = sorted([k for k in STORE if k[0] == ds and k[1] == proto])
                if not ks:
                    continue
                for layer in LAYERS:
                    for mname, col in METRICS.items():
                        pooled = {k: [] for k in LADDER}
                        f1 = {k: [] for k in LADDER}
                        pairs = RUNGS + [(k, "euclid_text") for k in LADDER[1:]]
                        per_cell = {p: [] for p in pairs}
                        for k in ks:
                            r = STORE[k]
                            idx = [q for q in r["qids"]
                                   if (qset == "all_qh" or q in r["answerable"])
                                   and (layer == "ALL" or r["layer"].get(q) == layer)]
                            if not idx:
                                continue
                            for sysname in LADDER:
                                pooled[sysname].append(r["recs"][sysname].loc[idx, col].values)
                                f1[sysname].append(micro_f1(r["recs"][sysname].loc[idx]))
                            for (a, b) in pairs:
                                va = r["recs"][a].loc[idx, col].values
                                vb = r["recs"][b].loc[idx, col].values
                                _, p, _ = wilcoxon_signed_rank(va, vb)
                                per_cell[(a, b)].append({"seed": k[2], "n": len(idx),
                                                         "diff": float((va - vb).mean()),
                                                         "p_value": p})
                        if not pooled[LADDER[0]]:
                            continue
                        bb = block_bootstrap({k: np.concatenate(v) for k, v in pooled.items()},
                                             n_boot=args.n_boot)
                        for sysname in LADDER:
                            mm, lo, hi = bb_ci(bb, sysname)
                            rows.append({"section": "level", "query_set": qset, "dataset": ds,
                                         "protocol": proto, "layer": layer, "metric": mname,
                                         "system": sysname, "n": int(bb["n"]), "value": mm,
                                         "lo": lo, "hi": hi, "n_cells": len(ks),
                                         "anc_f1_micro": float(np.mean(f1[sysname]))})
                        for (a, b) in pairs:
                            d = np.array([x["diff"] for x in per_cell[(a, b)]])
                            h = holm_correction(np.array([x["p_value"] for x in per_cell[(a, b)]]))
                            mm, lo, hi = bb_diff(bb, a, b)
                            rows.append({"section": "rung" if (a, b) in RUNGS else "vs_text",
                                         "query_set": qset, "dataset": ds, "protocol": proto,
                                         "layer": layer, "metric": mname,
                                         "system": f"{a}-{b}", "n": int(bb["n"]), "value": mm,
                                         "lo": lo, "hi": hi, "n_cells": len(d),
                                         "mean_over_cells": float(d.mean()),
                                         "n_positive": int((d > 0).sum()),
                                         "n_cells_holm_reject": int(h["reject"].sum()),
                                         "per_cell": ";".join(f"s{x['seed']}={x['diff']:+.4f}"
                                                              for x in per_cell[(a, b)])})
    pd.DataFrame(rows).to_csv(OUT / f"ablation_ladder{args.tag}.csv", index=False)
    print(f"[write] ablation_ladder{args.tag}.csv  {len(rows)} rows")

    # ------------------- T2.6.2 alpha sensitivity ---------------------------
    arows = []
    for qset in ("inductive_eval",):
        for ds in args.datasets:
            for proto in args.protocols:
                ks = sorted([k for k in STORE if k[0] == ds and k[1] == proto])
                if not ks:
                    continue
                pooled = {a: [] for a in WGRID}
                tuned, fixed = [], []
                per_seed = {a: [] for a in WGRID}
                for k in ks:
                    r = STORE[k]
                    idx = [q for q in r["qids"]
                           if (qset == "all_qh" or q in r["answerable"])]
                    for a in WGRID:
                        v = r["curve"][a].loc[idx, "hits10"].values
                        pooled[a].append(v)
                        per_seed[a].append(float(v.mean()))
                    tuned.append(float(r["recs"]["alpha_const"].loc[idx, "hits10"].mean()))
                    fixed.append(float(r["curve"][ALPHA_PUBLISHED].loc[idx, "hits10"].mean()))
                bb = block_bootstrap({f"a{a}": np.concatenate(v) for a, v in pooled.items()},
                                     n_boot=args.n_boot)
                vals, his, los = {}, {}, {}
                for a in WGRID:
                    m, lo, hi = bb_ci(bb, f"a{a}")
                    vals[a], los[a], his[a] = m, lo, hi
                peak = max(vals, key=lambda a: vals[a])
                half = (his[peak] - los[peak]) / 2.0
                plateau = [a for a in WGRID if vals[a] >= vals[peak] - half]
                # The CI-half-width criterion is a statement about precision --
                # with ~2e4 pooled queries the CI is tight, so it flags a narrow
                # plateau even for a visibly broad hill. The fraction-of-peak-gain
                # band is the interpretable companion: which alphas still deliver
                # most of what the best alpha delivers over alpha = 0.
                gain = {a: vals[a] - vals[0.0] for a in WGRID}
                gpk = gain[peak]
                band80 = [a for a in WGRID if gpk > 0 and gain[a] >= 0.80 * gpk]
                d = np.array(tuned) - np.array(fixed)
                for a in WGRID:
                    arows.append({"dataset": ds, "protocol": proto, "query_set": qset,
                                  "alpha": a, "test_hits10": vals[a], "lo": los[a],
                                  "hi": his[a], "n": int(bb["n"]),
                                  "per_seed": ";".join(f"s{k[2]}={x:+.4f}"
                                                       for k, x in zip(ks, per_seed[a])),
                                  "is_peak": int(a == peak), "in_plateau": int(a in plateau),
                                  "plateau_lo": min(plateau), "plateau_hi": max(plateau),
                                  "plateau_width": len(plateau),
                                  "ci_half_width_at_peak": half,
                                  "gain_over_alpha0": gain[a],
                                  "frac_of_peak_gain": (gain[a] / gpk) if gpk > 0 else np.nan,
                                  "band80_lo": min(band80) if band80 else np.nan,
                                  "band80_hi": max(band80) if band80 else np.nan,
                                  "band80_width": len(band80),
                                  "tuned_minus_fixed04_mean": float(d.mean()),
                                  "tuned_minus_fixed04_max": float(d.max()),
                                  "tuned_per_seed": ";".join(f"{x:.4f}" for x in tuned),
                                  "fixed04_per_seed": ";".join(f"{x:.4f}" for x in fixed)})
    pd.DataFrame(arows).to_csv(OUT / f"alpha_sensitivity{args.tag}.csv", index=False)
    print(f"[write] alpha_sensitivity{args.tag}.csv  {len(arows)} rows")

    # ---- per-query dump so any (system, metric, layer) can be re-aggregated
    #      per seed -- Table 2 of the paper reports mean +/- std over seeds.
    dump = []
    for (ds, proto, s), r in STORE.items():
        for q in r["qids"]:
            row = {"dataset": ds, "protocol": proto, "seed": s, "qid": q,
                   "layer": r["layer"].get(q),
                   "answerable": int(q in r["answerable"])}
            for sysname in LADDER:
                rec = r["recs"][sysname].loc[q]
                for mname, col in METRICS.items():
                    row[f"{sysname}__{col}"] = float(rec[col])
                row[f"{sysname}__anc_tp"] = int(rec["anc_tp"])
                row[f"{sysname}__anc_fp"] = int(rec["anc_fp"])
                row[f"{sysname}__anc_fn"] = int(rec["anc_fn"])
            dump.append(row)
    pd.DataFrame(dump).to_csv(OUT / f"ladder_perquery{args.tag}.csv", index=False)
    print(f"[write] ladder_perquery{args.tag}.csv  {len(dump)} rows")


if __name__ == "__main__":
    main()
