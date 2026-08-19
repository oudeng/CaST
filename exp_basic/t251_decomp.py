#!/usr/bin/env python
"""T2.5.1c -- capture / leakage decomposition and the oracle-feasible gap.

The total gain of a routed system over a reference system is exactly

    total = (1/N) * sum_i [ m_i(routed) - m_i(ref) ]
          = capture - leakage
    capture = (1/N) * sum_{i : true stratum == L-zero}          [ m_i(routed) - m_i(ref) ]
    leakage = -(1/N) * sum_{i : true stratum in {L-sub,L-part}}  [ m_i(routed) - m_i(ref) ]

an identity, not a model: every query is in exactly one stratum and contributes
to exactly one term. Two references are reported, and they answer two different
questions:

  ref = euclid_text   "is the routed system better than a plain text index?"
                      -- the question the pre-registered verdict framework asks.
  ref = alpha_const   "does knowing the stratum add anything BEYOND a single
                      mixing weight tuned on val?" -- the question that decides
                      whether the paper's method is *routing* or merely *weight
                      calibration*. Phase 1 (T1.5b) already showed a tuned
                      constant alpha beats alpha=0 on Q-H, so without this
                      reference a positive routing result would be unattributable.

Break-even precision is computed at MATCHED mixing levels: the two-level router
switches between alpha_lo and alpha_hi, so the relevant per-query gain and loss
are m(alpha_hi) - m(alpha_lo) inside and outside L-zero. Those two constant-alpha
vectors are re-ranked here from the cached pools (the same cache the main script
uses), so the decomposition is exact rather than inferred.

Reads data_R1/routing/pq_store.pkl and reports/phase2_5/routing_selection.csv.
Writes reports/phase2_5/routing_decomposition.csv.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t251_common import GEOMETRY, ROUT, cell_name

from hyem.eval.stats import bootstrap_ci

OUT = Path("CAST_ROOT/reports/phase2_5")
SYSTEMS = ["euclid_text", "quam_soft", "alpha_const", "oracle_hard", "oracle_two_level",
           "feasible_hard", "feasible_two_level", "feasible_soft", "feasible_linear"]
ROUTED = [s for s in SYSTEMS if s not in ("euclid_text",)]
REFS = ["euclid_text", "alpha_const"]
MCOL = {"QH_parent_hits10": "hits10", "QH_parent_mrr": "rr", "QH_parent_hits5": "hits5"}


def level_records(ds, proto, dim, seed, alphas, col):
    """Per-query metric at a set of CONSTANT alphas, on the test cache."""
    from t251_routing import records
    from hyem.eval.candidates import CandidateCache
    cell = cell_name(ds, GEOMETRY, proto, dim, seed)
    c = CandidateCache.load(ROUT / "cache" / f"{cell}_test.npz")
    side = json.loads((ROUT / "cache" / f"{cell}_test_side.json").read_text())
    return {a: records(c, side, float(a)) for a in alphas}, list(c.qids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    ap.add_argument("--metric", default="QH_parent_hits10")
    args = ap.parse_args()
    col = MCOL[args.metric]

    store = pickle.load(open(ROUT / f"pq_store{args.tag}.pkl", "rb"))
    SEL = pd.read_csv(OUT / f"routing_selection{args.tag}.csv")
    SELi = SEL.set_index(["dataset", "protocol", "dim", "seed"])
    cells = sorted(store.keys())

    # --- per-cell matched-level vectors (for break-even precision) ------------
    LEV = {}
    for (ds, proto, dim, seed) in cells:
        h = SELi.loc[(ds, proto, dim, seed)]
        al = sorted({float(h["f_lo"]), float(h["f_hi"]),
                     float(h["o_lo"]), float(h["o_hi"])})
        LEV[(ds, proto, dim, seed)] = level_records(ds, proto, dim, seed, al, col)[0]
        print(f"[lev ] {ds} {proto} d{dim} s{seed}: alphas={al}")

    rows = []
    for qset in ("inductive_eval", "all_qh"):
        for (ds, proto, dim) in sorted({(k[0], k[1], k[2]) for k in cells}):
            seedlist = sorted(k[3] for k in cells if k[:3] == (ds, proto, dim))
            for sgrp in [[s] for s in seedlist] + [seedlist]:
                sname = sgrp[0] if len(sgrp) == 1 else "pooled"
                V, lzs, ps, lo_v, hi_v, olo_v, ohi_v = {s: [] for s in SYSTEMS}, [], [], [], [], [], []
                hp = []
                for s in sgrp:
                    k = (ds, proto, dim, s)
                    if k not in store:
                        continue
                    d = store[k]
                    idx = [q for q in d["qids"] if (qset == "all_qh" or q in d["answerable"])]
                    pos = {q: i for i, q in enumerate(d["qids"])}
                    for sysname in SYSTEMS:
                        V[sysname].append(d["recs"][sysname].loc[idx, col].values)
                    lzs.append(np.array([1.0 if d["layer"].get(q) == "L-zero" else 0.0
                                         for q in idx]))
                    ps.append(np.array([d["p"][pos[q]] for q in idx]))
                    h = SELi.loc[(ds, proto, dim, s)]
                    hp.append({kk: float(h[kk]) for kk in
                               ("f_lo", "f_hi", "tau_2l", "o_lo", "o_hi", "alpha_c", "tau")})
                    L = LEV[k]
                    lo_v.append(L[float(h["f_lo"])].loc[idx, col].values)
                    hi_v.append(L[float(h["f_hi"])].loc[idx, col].values)
                    olo_v.append(L[float(h["o_lo"])].loc[idx, col].values)
                    ohi_v.append(L[float(h["o_hi"])].loc[idx, col].values)
                if not lzs:
                    continue
                V = {s: np.concatenate(v) for s, v in V.items()}
                lz = np.concatenate(lzs) > 0
                p = np.concatenate(ps)
                lo_v, hi_v = np.concatenate(lo_v), np.concatenate(hi_v)
                olo_v, ohi_v = np.concatenate(olo_v), np.concatenate(ohi_v)
                N = len(lz)

                # break-even precision at the MATCHED two-level weights
                dlev = hi_v - lo_v
                C = float(dlev[lz].mean()); Lk = float(-dlev[~lz].mean())
                pstar = Lk / (Lk + C) if (Lk + C) != 0 else np.nan
                # ...and at the shipped gate weight (the pre-registered version)
                dg = V["quam_soft"] - V["euclid_text"]
                Cg = float(dg[lz].mean()); Lg = float(-dg[~lz].mean())
                pstar_gate = Lg / (Lg + Cg) if (Lg + Cg) != 0 else np.nan

                # post-hoc best threshold at the matched levels (diagnostic only)
                grid = np.unique(np.concatenate([np.quantile(p, np.linspace(0, 1, 401)), [1.01]]))
                tot = np.array([np.mean(np.where(p >= t, hi_v, lo_v) - lo_v) for t in grid])
                jbest = int(np.argmax(tot))
                best_tau, best_tot = float(grid[jbest]), float(tot[jbest])
                oracle_2l_tot = float(np.mean(np.where(lz, ohi_v, olo_v) - V["alpha_const"]))

                for ref in REFS:
                    for sysname in ROUTED:
                        if sysname == ref:
                            continue
                        gain = V[sysname] - V[ref]
                        cap = float(gain[lz].sum() / N)
                        leak = float(-gain[~lz].sum() / N)
                        e_tot = bootstrap_ci(gain)
                        e_cap = bootstrap_ci(np.where(lz, gain, 0.0))
                        e_leak = bootstrap_ci(np.where(~lz, -gain, 0.0))
                        on = None
                        if sysname == "feasible_two_level":
                            on = p >= np.mean([h["tau_2l"] for h in hp])
                        elif sysname == "feasible_hard":
                            on = p >= np.mean([h["tau"] for h in hp])
                        elif sysname in ("oracle_hard", "oracle_two_level"):
                            on = lz
                        rows.append({
                            "query_set": qset, "reference": ref, "dataset": ds,
                            "protocol": proto, "dim": dim, "seed": sname,
                            "metric": args.metric, "system": sysname,
                            "n": N, "n_lzero": int(lz.sum()), "lzero_share": float(lz.mean()),
                            "mean_system": float(V[sysname].mean()),
                            "mean_reference": float(V[ref].mean()),
                            "total": e_tot.mean, "total_lo": e_tot.lo, "total_hi": e_tot.hi,
                            "capture": cap, "capture_lo": e_cap.lo, "capture_hi": e_cap.hi,
                            "leakage": leak, "leakage_lo": -e_leak.hi, "leakage_hi": -e_leak.lo,
                            "identity_residual": float(e_tot.mean - (cap - leak)),
                            "routed_share": float(on.mean()) if on is not None else np.nan,
                            "route_precision": float((on & lz).sum() / max(1, on.sum()))
                                               if on is not None else np.nan,
                            "route_recall": float((on & lz).sum() / max(1, lz.sum()))
                                            if on is not None else np.nan,
                            "break_even_precision_matched": pstar,
                            "break_even_precision_gate": pstar_gate,
                            "lzero_margin_matched": C, "other_margin_matched": -Lk,
                            "lzero_margin_gate": Cg, "other_margin_gate": -Lg,
                            "oracle_two_level_total_vs_alpha_const": oracle_2l_tot,
                            "best_tau_posthoc": best_tau,
                            "best_tau_total_posthoc_vs_lo": best_tot,
                            "alpha_c": np.mean([h["alpha_c"] for h in hp]),
                            "f_lo": np.mean([h["f_lo"] for h in hp]),
                            "f_hi": np.mean([h["f_hi"] for h in hp]),
                            "tau_2l": np.mean([h["tau_2l"] for h in hp]),
                        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"routing_decomposition{args.tag}.csv", index=False)
    print(f"[write] routing_decomposition{args.tag}.csv  {len(df)} rows")
    for ref in REFS:
        q = df[(df.query_set == "inductive_eval") & (df.seed == "pooled") & (df.dim == 256)
               & (df.protocol == "inductive") & (df.reference == ref)]
        print(f"\n===== reference = {ref} (inductive, d=256, pooled) =====")
        print(q[["dataset", "system", "total", "total_lo", "total_hi", "capture", "leakage",
                 "routed_share", "route_precision", "route_recall",
                 "break_even_precision_matched"]].to_string(index=False))


if __name__ == "__main__":
    main()
