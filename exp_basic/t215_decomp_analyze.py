"""T2.15 addendum -- T2.16's bootstrap, run on the T2.15 full-ontology cells.

Verbatim copy of data_R1/recov/t216_analyze.py with one change: the wide
summary path is $T216_WIDE (default under data_R1/fullscale/) instead of the
hard-coded data_R1/recov/summary_wide.csv, which belongs to T2.16.

Original header follows.

T2.16 -- bootstrap the recoverability decomposition and emit the tidy long CSV.

Input : data_R1/recov/cells_raw.npz  (per-item arrays from t216_extract.py)
Output: reports/phase2/recoverability_decomp.csv
        data_R1/recov/summary_wide.csv (convenience, wide layout)

All CIs are percentile bootstrap, B=2000.
 * query-level quantities (oracle / end-to-end / decomposition factors) resample
   the QH test queries, with the SAME resampled index set shared across dims and
   across geometries within one (dataset, seed) -- so ratios and geometry
   contrasts are paired.
 * node-level quantities (eps) resample all N nodes; ridge quantities (R^2,
   delta) resample the held-out node split.  rho = eps/delta combines the two
   within a replicate.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = "CAST_ROOT/code_HyEm"
REPORTS = "CAST_ROOT/reports/phase2"
NPZ = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/data_R1/recov/cells_raw.npz"
B = 2000
GEOMS = ["lorentz", "euclidean"]
OUT_CSV = os.environ.get("T216_OUT", f"{REPORTS}/recoverability_decomp.csv")
APPEND = os.environ.get("T216_APPEND", "")
LABEL = os.environ.get("T216_LABEL", "")   # suffix appended to the dataset column

z = np.load(NPZ, allow_pickle=True)
meta = json.loads(str(z["meta"]))
keys = [k.split("||")[0] for k in z.files if "||" in k]
SEEDS = sorted({int(k.split("|")[3]) for k in keys})
DSETS = sorted({k.split("|")[1] for k in keys}, reverse=True)
DIMS = sorted({int(k.split("|")[2]) for k in keys})
print("seeds", SEEDS, "dsets", DSETS, "dims", DIMS)


def get(geom, ds, d, seed, name):
    return z[f"{geom}|{ds}|{d}|{seed}||{name}"]


def ci(a):
    a = np.asarray(a, dtype=float)
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


rows = []


def add(geom, ds, dim, seed, quantity, value, lo, hi, n):
    rows.append(dict(geometry=geom, dataset=ds + LABEL, dim=dim, seed=seed,
                     quantity=quantity, value=value, lo=lo, hi=hi, n=n))


# ---------------------------------------------------------------------------
# per (dataset, seed): one shared set of bootstrap resamplings
# ---------------------------------------------------------------------------
boot = {}          # (geom,ds,d,seed) -> dict of B-length bootstrap arrays
point = {}         # (geom,ds,d,seed) -> dict of point estimates

for ds in DSETS:
    for seed in SEEDS:
        rng = np.random.default_rng(1000 + 17 * seed + (0 if ds == "hpo" else 1))
        keep = get(GEOMS[0], ds, DIMS[0], seed, "keep").astype(bool)
        n_q = int(keep.sum())
        Qi = rng.integers(0, n_q, size=(B, n_q))
        N = len(get(GEOMS[0], ds, DIMS[0], seed, "nn"))
        Ni = rng.integers(0, N, size=(B, N))
        n_te = len(get(GEOMS[0], ds, DIMS[0], seed, "ridge_resid"))
        Ti = rng.integers(0, n_te, size=(B, n_te))
        for geom in GEOMS:
            for d in DIMS:
                k = (geom, ds, d, seed)
                orc = (get(geom, ds, d, seed, "rank_oracle")[keep] <= 10).astype(np.float64)
                e2e = (get(geom, ds, d, seed, "rank_e2e")[keep] <= 10).astype(np.float64)
                e2n = (get(geom, ds, d, seed, "rank_e2e_nofocus")[keep] <= 10).astype(np.float64)
                nn = get(geom, ds, d, seed, "nn").astype(np.float64)
                res = get(geom, ds, d, seed, "ridge_resid")
                ssr = get(geom, ds, d, seed, "ridge_ss_res")
                sst = get(geom, ds, d, seed, "ridge_ss_tot")
                rr = get(geom, ds, d, seed, "rank_ridge")
                rr_m = rr >= 0
                rrh = (rr[rr_m] <= 10).astype(np.float64)

                b_orc = orc[Qi].mean(1)
                b_e2e = e2e[Qi].mean(1)
                b_e2n = e2n[Qi].mean(1)
                b_eps = np.median(nn[Ni], axis=1)
                b_del = np.median(res[Ti], axis=1)
                b_r2 = 1.0 - ssr[Ti].sum(1) / sst[Ti].sum(1)
                Ri = rng.integers(0, len(rrh), size=(B, len(rrh)))
                b_rrh = rrh[Ri].mean(1)

                boot[k] = dict(oracle=b_orc, e2e=b_e2e, e2e_nofocus=b_e2n,
                               eps=b_eps, delta=b_del, rho=b_eps / b_del,
                               r2=b_r2, ridge_h10=b_rrh)
                point[k] = dict(oracle=orc.mean(), e2e=e2e.mean(), e2e_nofocus=e2n.mean(),
                                eps=float(np.median(nn)), delta=float(np.median(res)),
                                rho=float(np.median(nn)) / float(np.median(res)),
                                r2=float(1.0 - ssr.sum() / sst.sum()),
                                ridge_h10=float(rrh.mean()),
                                n_q=n_q, n_node=N, n_te=n_te, n_ridge_q=int(rr_m.sum()))

NAMES = dict(oracle=("oracle_parent_hits10", "n_q"),
             e2e=("e2e_parent_hits10", "n_q"),
             e2e_nofocus=("e2e_parent_hits10_nofocus", "n_q"),
             eps=("eps_nn_median", "n_node"),
             delta=("delta_resid_median", "n_te"),
             rho=("rho_resolution_margin", "n_te"),
             r2=("ridge_R2_heldout", "n_te"),
             ridge_h10=("ridge_probe_parent_hits10", "n_ridge_q"))

for (geom, ds, d, seed), pt in point.items():
    for key, (qname, ncol) in NAMES.items():
        lo, hi = ci(boot[(geom, ds, d, seed)][key])
        add(geom, ds, str(d), str(seed), qname, float(pt[key]), lo, hi, int(pt[ncol]))

# ---------------------------------------------------------------------------
# multiplicative decomposition:  total = geometry x recoverability
#   geometry factor        G = oracle(256)/oracle(32)
#   total factor           T = e2e(256)/e2e(32)
#   recoverability factor  Rc = T / G
#   share of the log effect attributable to geometry = log G / log T
# ---------------------------------------------------------------------------
DEC = ["total_factor", "geometry_factor", "recoverability_factor", "geometry_log_share"]


def decomp(bo_lo, bo_hi, be_lo, be_hi):
    G = bo_hi / bo_lo
    T = be_hi / be_lo
    Rc = T / G
    share = np.log(G) / np.log(T)
    return dict(total_factor=T, geometry_factor=G, recoverability_factor=Rc,
                geometry_log_share=share)


dec_boot, dec_pt = {}, {}
for geom in GEOMS:
    for ds in DSETS:
        for seed in SEEDS:
            b = boot[(geom, ds, 32, seed)], boot[(geom, ds, 256, seed)]
            p = point[(geom, ds, 32, seed)], point[(geom, ds, 256, seed)]
            db = decomp(b[0]["oracle"], b[1]["oracle"], b[0]["e2e"], b[1]["e2e"])
            dp = decomp(np.array([p[0]["oracle"]]), np.array([p[1]["oracle"]]),
                        np.array([p[0]["e2e"]]), np.array([p[1]["e2e"]]))
            dec_boot[(geom, ds, seed)] = db
            dec_pt[(geom, ds, seed)] = {k: float(v[0]) for k, v in dp.items()}
            for q in DEC:
                lo, hi = ci(db[q])
                add(geom, ds, "256/32", str(seed), q, dec_pt[(geom, ds, seed)][q],
                    lo, hi, point[(geom, ds, 32, seed)]["n_q"])

# seed-pooled (geometric mean over seeds for the factors, arithmetic for the share)
for geom in GEOMS:
    for ds in DSETS:
        nq = sum(point[(geom, ds, 32, s)]["n_q"] for s in SEEDS)
        for q in DEC:
            stack = np.stack([dec_boot[(geom, ds, s)][q] for s in SEEDS])
            pooled = np.exp(np.log(stack).mean(0)) if q != "geometry_log_share" else stack.mean(0)
            ptv = np.array([dec_pt[(geom, ds, s)][q] for s in SEEDS])
            pv = float(np.exp(np.log(ptv).mean())) if q != "geometry_log_share" else float(ptv.mean())
            lo, hi = ci(pooled)
            add(geom, ds, "256/32", "pooled", q, pv, lo, hi, nq)

# ---------------------------------------------------------------------------
# Task 4: do the two geometries decompose alike?  paired contrasts
# ---------------------------------------------------------------------------
for ds in DSETS:
    nq = sum(point[("lorentz", ds, 32, s)]["n_q"] for s in SEEDS)
    for q in DEC:
        L = np.stack([dec_boot[("lorentz", ds, s)][q] for s in SEEDS])
        E = np.stack([dec_boot[("euclidean", ds, s)][q] for s in SEEDS])
        if q == "geometry_log_share":
            diff = L.mean(0) - E.mean(0)
            pv = float(np.mean([dec_pt[("lorentz", ds, s)][q] for s in SEEDS])
                       - np.mean([dec_pt[("euclidean", ds, s)][q] for s in SEEDS]))
            name = q + "_diff_lorentz_minus_euclidean"
        else:
            diff = np.exp(np.log(L).mean(0) - np.log(E).mean(0))
            pv = float(np.exp(np.mean(np.log([dec_pt[("lorentz", ds, s)][q] for s in SEEDS]))
                              - np.mean(np.log([dec_pt[("euclidean", ds, s)][q] for s in SEEDS]))))
            name = q + "_ratio_lorentz_over_euclidean"
        lo, hi = ci(diff)
        add("contrast", ds, "256/32", "pooled", name, pv, lo, hi, nq)

# per-dim paired geometry contrasts on the two probes
for ds in DSETS:
    for d in DIMS:
        for key, qname in (("oracle", "oracle_parent_hits10"), ("e2e", "e2e_parent_hits10"),
                           ("r2", "ridge_R2_heldout"), ("rho", "rho_resolution_margin")):
            L = np.stack([boot[("lorentz", ds, d, s)][key] for s in SEEDS]).mean(0)
            E = np.stack([boot[("euclidean", ds, d, s)][key] for s in SEEDS]).mean(0)
            pv = float(np.mean([point[("lorentz", ds, d, s)][key] for s in SEEDS])
                       - np.mean([point[("euclidean", ds, d, s)][key] for s in SEEDS]))
            lo, hi = ci(L - E)
            add("contrast", ds, str(d), "pooled", qname + "_diff_lorentz_minus_euclidean",
                pv, lo, hi, sum(point[("lorentz", ds, d, s)]["n_q"] for s in SEEDS))

# ---------------------------------------------------------------------------
# seed-pooled per-dim means of every primary quantity
# ---------------------------------------------------------------------------
for geom in GEOMS:
    for ds in DSETS:
        for d in DIMS:
            for key, (qname, ncol) in NAMES.items():
                stack = np.stack([boot[(geom, ds, d, s)][key] for s in SEEDS]).mean(0)
                pv = float(np.mean([point[(geom, ds, d, s)][key] for s in SEEDS]))
                lo, hi = ci(stack)
                add(geom, ds, str(d), "pooled", qname, pv, lo, hi,
                    sum(point[(geom, ds, d, s)][ncol] for s in SEEDS))

# ---------------------------------------------------------------------------
# Task 3: correlation of the resolution margin with Q-H performance
#   (corroborative only -- see the caveat in the report)
# ---------------------------------------------------------------------------
def spearman(x, y):
    def rk(a):
        o = np.argsort(np.argsort(a, axis=-1), axis=-1).astype(float)
        return o
    return pearson(rk(x), rk(y))


def pearson(x, y):
    x = x - x.mean(-1, keepdims=True)
    y = y - y.mean(-1, keepdims=True)
    return (x * y).sum(-1) / np.sqrt((x * x).sum(-1) * (y * y).sum(-1) + 1e-300)


for geom in (GEOMS if len(DIMS) >= 4 else []):
    for ds in DSETS:
        # within-cell, 4 dims, per seed then averaged
        sp, pe = [], []
        sp_p, pe_p = [], []
        for s in SEEDS:
            X = np.stack([boot[(geom, ds, d, s)]["rho"] for d in DIMS], axis=-1)
            Y = np.stack([boot[(geom, ds, d, s)]["e2e"] for d in DIMS], axis=-1)
            sp.append(spearman(X, Y)); pe.append(pearson(X, Y))
            xp = np.array([[point[(geom, ds, d, s)]["rho"] for d in DIMS]])
            yp = np.array([[point[(geom, ds, d, s)]["e2e"] for d in DIMS]])
            sp_p.append(spearman(xp, yp)[0]); pe_p.append(pearson(xp, yp)[0])
        lo, hi = ci(np.stack(sp).mean(0))
        add(geom, ds, "32-256", "pooled", "spearman_rho_vs_e2e", float(np.mean(sp_p)), lo, hi, 4)
        lo, hi = ci(np.stack(pe).mean(0))
        add(geom, ds, "32-256", "pooled", "pearson_rho_vs_e2e", float(np.mean(pe_p)), lo, hi, 4)
        # the caveat: d itself, and eps alone, as monotone-in-d null comparators
        for cname, ckey in (("dim", None), ("eps", "eps"), ("delta", "delta"), ("r2", "r2")):
            sp2, sp2p = [], []
            for s in SEEDS:
                if ckey is None:
                    X = np.tile(np.array(DIMS, dtype=float), (B, 1))
                    xp = np.array([DIMS], dtype=float)
                else:
                    X = np.stack([boot[(geom, ds, d, s)][ckey] for d in DIMS], axis=-1)
                    xp = np.array([[point[(geom, ds, d, s)][ckey] for d in DIMS]])
                Y = np.stack([boot[(geom, ds, d, s)]["e2e"] for d in DIMS], axis=-1)
                yp = np.array([[point[(geom, ds, d, s)]["e2e"] for d in DIMS]])
                sp2.append(spearman(X, Y)); sp2p.append(spearman(xp, yp)[0])
            lo, hi = ci(np.stack(sp2).mean(0))
            add(geom, ds, "32-256", "pooled", f"spearman_{cname}_vs_e2e_NULLCOMPARATOR",
                float(np.mean(sp2p)), lo, hi, 4)

# cross-ontology pooled correlation (8 cells, the T2.3 protocol)
for geom in (GEOMS if len(DIMS) >= 4 and len(DSETS) >= 2 else []):
    cells = [(ds, d) for ds in DSETS for d in DIMS]
    for s in SEEDS:
        pass
    X = np.stack([np.stack([boot[(geom, ds, d, s)]["rho"] for s in SEEDS]).mean(0)
                  for ds, d in cells], axis=-1)
    Y = np.stack([np.stack([boot[(geom, ds, d, s)]["e2e"] for s in SEEDS]).mean(0)
                  for ds, d in cells], axis=-1)
    xp = np.array([[np.mean([point[(geom, ds, d, s)]["rho"] for s in SEEDS]) for ds, d in cells]])
    yp = np.array([[np.mean([point[(geom, ds, d, s)]["e2e"] for s in SEEDS]) for ds, d in cells]])
    lo, hi = ci(spearman(X, Y))
    add(geom, "both", "32-256", "pooled", "spearman_rho_vs_e2e_pooled8cells",
        float(spearman(xp, yp)[0]), lo, hi, 8)
    lo, hi = ci(pearson(X, Y))
    add(geom, "both", "32-256", "pooled", "pearson_rho_vs_e2e_pooled8cells",
        float(pearson(xp, yp)[0]), lo, hi, 8)

df = pd.DataFrame(rows)[["geometry", "dataset", "dim", "seed", "quantity",
                         "value", "lo", "hi", "n"]]
os.makedirs(REPORTS, exist_ok=True)
if APPEND and os.path.exists(OUT_CSV):
    prev = pd.read_csv(OUT_CSV, dtype={"dim": str, "seed": str})
    prev = prev[~prev.dataset.isin(set(df.dataset))]
    df_out = pd.concat([prev, df], ignore_index=True)
else:
    df_out = df
df_out.to_csv(OUT_CSV, index=False)
print("wrote", OUT_CSV, len(df_out), "rows")

w = df[(df.seed == "pooled")].pivot_table(index=["geometry", "dataset", "dim"],
                                          columns="quantity", values="value")
w.to_csv(os.environ.get("T216_WIDE", f"{ROOT}/data_R1/fullscale/decomp_summary_wide.csv"))

pd.set_option("display.width", 250)


def show(sub, cols=None):
    t = sub.copy()
    t["ci"] = t.apply(lambda r: f"{r.value:.4g} [{r.lo:.4g}, {r.hi:.4g}]", axis=1)
    return t.pivot_table(index=["geometry", "dataset"], columns="quantity",
                         values="ci", aggfunc="first")


print("\n===== DECOMPOSITION (seed-pooled, 256/32) =====")
print(show(df[(df.seed == "pooled") & (df.dim == "256/32")]).to_string())
print("\n===== PER-DIM (seed-pooled) =====")
for q in ["oracle_parent_hits10", "e2e_parent_hits10", "ridge_R2_heldout",
          "eps_nn_median", "delta_resid_median", "rho_resolution_margin"]:
    sub = df[(df.seed == "pooled") & (df.quantity == q)
             & (df.dim.isin([str(x) for x in DIMS]))]
    t = sub.copy()
    t["ci"] = t.apply(lambda r: f"{r.value:.4f} [{r.lo:.4f},{r.hi:.4f}]", axis=1)
    print(f"\n-- {q}")
    print(t.pivot_table(index=["geometry", "dataset"], columns="dim", values="ci",
                        aggfunc="first")[[str(x) for x in DIMS]].to_string())
if (df.dim == "32-256").any():
    print("\n===== CORRELATIONS =====")
    print(show(df[(df.dim == "32-256")]).to_string())
