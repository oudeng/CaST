#!/usr/bin/env python
"""T2.22 step 4: degradation *slope* of the retention curve, with a query bootstrap.

Phase 1 rejected "hard routing fails catastrophically" because hard routing's
retention tracked 1 - p, i.e. it was linear. At d=256 the same question has a
sharper answer: fit retention = 1 + b*p by OLS over the six p and report b with
a bootstrap CI (queries resampled once, the whole curve refitted per resample).

b = -1 is the "flip destroys the query" limit; b_soft / b_hard is the graceful-
degradation factor, and the lorentz - twin difference in b is the G0 check on
the slope rather than on a single p.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

GEOMS = ["lorentz", "euclidean"]
DATASETS = ["hpo", "do"]
PS = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
FAMILIES = ["QE", "QH", "QM"]
METRICS = ["hits10", "mrr"]
N_BOOT = 10000
SEED = 12345


def slope_boots(z, syst, metric, mask, idx):
    """(n_boot,) bootstrap slopes of retention vs p, plus the point estimate."""
    x0 = z[f"{syst}|0.0|{metric}"].mean(axis=0)[mask]
    cur = np.stack([z[f"{syst}|{p}|{metric}"].mean(axis=0)[mask] for p in PS])  # (6, n)
    den_b = x0[idx].mean(axis=1)                       # (n_boot,)
    num_b = np.stack([c[idx].mean(axis=1) for c in cur])   # (6, n_boot)
    ret_b = num_b / den_b                              # (6, n_boot)
    pc = PS - PS.mean()
    b_b = (pc[:, None] * (ret_b - ret_b.mean(axis=0))).sum(axis=0) / (pc ** 2).sum()
    ret = cur.mean(axis=1) / x0.mean()
    b = (pc * (ret - ret.mean())).sum() / (pc ** 2).sum()
    return float(b), b_b


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gflip_root", default="data_R1/gflip256")
    ap.add_argument("--report_dir", default="../reports/phase2")
    ap.add_argument("--dim", type=int, default=256)
    args = ap.parse_args()

    root, rep = Path(args.gflip_root), Path(args.report_dir)
    Z = {(g, d): np.load(root / "arrays" / f"{g}_{d}_dim{args.dim}.npz", allow_pickle=True)
         for g in GEOMS for d in DATASETS}

    rows = []
    for ds in DATASETS:
        qt = np.asarray(list(Z[("lorentz", ds)]["qtypes"]))
        for fam in FAMILIES:
            mask = qt == fam
            n = int(mask.sum())
            idx = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
            for metric in METRICS:
                B = {}
                for geom in GEOMS:
                    for syst in ("hard", "soft"):
                        b, bb = slope_boots(Z[(geom, ds)], syst, metric, mask, idx)
                        B[(geom, syst)] = bb
                        lo, hi = np.percentile(bb, [2.5, 97.5])
                        rows.append({"dataset": ds, "family": fam, "metric": metric,
                                     "n": n, "geometry": geom, "system": syst,
                                     "quantity": "slope_b", "value": b,
                                     "lo": float(lo), "hi": float(hi)})
                for geom in GEOMS:
                    d = B[(geom, "soft")] - B[(geom, "hard")]
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    rows.append({"dataset": ds, "family": fam, "metric": metric, "n": n,
                                 "geometry": geom, "system": "soft-hard",
                                 "quantity": "slope_gap", "value": float(d.mean()),
                                 "lo": float(lo), "hi": float(hi)})
                dd = ((B[("lorentz", "soft")] - B[("lorentz", "hard")])
                      - (B[("euclidean", "soft")] - B[("euclidean", "hard")]))
                lo, hi = np.percentile(dd, [2.5, 97.5])
                rows.append({"dataset": ds, "family": fam, "metric": metric, "n": n,
                             "geometry": "lorentz-euclidean", "system": "soft-hard",
                             "quantity": "slope_gap_geometry_diff", "value": float(dd.mean()),
                             "lo": float(lo), "hi": float(hi)})

    pd.DataFrame(rows).to_csv(rep / "gate_flip_d256_slopes.csv", index=False)
    print(f"[done] {len(rows)} rows -> {rep/'gate_flip_d256_slopes.csv'}")


if __name__ == "__main__":
    main()
