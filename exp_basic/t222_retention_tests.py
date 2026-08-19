#!/usr/bin/env python
"""T2.22 step 3: retention-level tests on the dumped per-query arrays.

Two questions the raw soft - hard difference cannot answer at d=256:

  Q1  at d=32 the gate sat on the wrong side of alpha*, so flipping it
      *improved* Q-H (retention up to 5.74). Retention is a ratio of means, so
      it needs its own bootstrap: resample queries once and recompute both the
      p=0 numerator and the p>0 denominator on the same resample.

  Q2  soft mixing already beats hard routing at p=0 on Q-H / Q-M at d=256
      (alpha* moved to 0.5-0.8), so "soft - hard grows with p" mixes a level
      effect into a slope effect. The scale-free quantity is
      retention_soft - retention_hard, and its geometry-paired version
      (lorentz - twin) is the G0 check.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

GEOMS = ["lorentz", "euclidean"]
DATASETS = ["hpo", "do"]
PS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
FAMILIES = ["QE", "QH", "QM"]
METRICS = ["hits10", "mrr"]
N_BOOT = 10000
SEED = 12345


def load(root: Path, geom: str, ds: str, dim: int):
    z = np.load(root / "arrays" / f"{geom}_{ds}_dim{dim}.npz", allow_pickle=True)
    return z


def ret_boot(x0: np.ndarray, xp: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Bootstrap distribution of mean(xp)/mean(x0) under a shared query resample."""
    return xp[idx].mean(axis=1) / x0[idx].mean(axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gflip_root", default="data_R1/gflip256")
    ap.add_argument("--report_dir", default="../reports/phase2")
    ap.add_argument("--dim", type=int, default=256)
    args = ap.parse_args()

    root, rep = Path(args.gflip_root), Path(args.report_dir)
    Z = {(g, d): load(root, g, d, args.dim) for g in GEOMS for d in DATASETS}

    rows, geo_rows = [], []
    for ds in DATASETS:
        qt = np.asarray(list(Z[("lorentz", ds)]["qtypes"]))
        assert list(Z[("lorentz", ds)]["qids"]) == list(Z[("euclidean", ds)]["qids"])
        for fam in FAMILIES:
            mask = qt == fam
            n = int(mask.sum())
            rng = np.random.default_rng(SEED)
            idx = rng.integers(0, n, size=(N_BOOT, n))     # one resample, shared
            for metric in METRICS:
                boots = {}
                for geom in GEOMS:
                    z = Z[(geom, ds)]
                    for syst in ("hard", "soft"):
                        x0 = z[f"{syst}|0.0|{metric}"].mean(axis=0)[mask]
                        for p in PS:
                            xp = z[f"{syst}|{p}|{metric}"].mean(axis=0)[mask]
                            b = ret_boot(x0, xp, idx)
                            boots[(geom, syst, p)] = b
                            per_seed_ret = (z[f"{syst}|{p}|{metric}"][:, mask].mean(axis=1)
                                            / x0.mean())
                            lo, hi = np.percentile(b, [2.5, 97.5])
                            rows.append({
                                "geometry": geom, "dataset": ds, "system": syst,
                                "p": p, "family": fam, "metric": metric, "n": n,
                                "n_seed": z[f"{syst}|{p}|{metric}"].shape[0],
                                "retention": float(xp.mean() / x0.mean()),
                                "ret_lo": float(lo), "ret_hi": float(hi),
                                "ret_seed_std": float(per_seed_ret.std(ddof=1))
                                if per_seed_ret.size > 1 else 0.0,
                                "gt_one": bool(lo > 1.0), "lt_one": bool(hi < 1.0),
                            })
                for p in PS:
                    for geom in GEOMS:
                        d = boots[(geom, "soft", p)] - boots[(geom, "hard", p)]
                        lo, hi = np.percentile(d, [2.5, 97.5])
                        geo_rows.append({
                            "dataset": ds, "family": fam, "metric": metric, "p": p,
                            "n": n, "quantity": "soft_ret_minus_hard_ret",
                            "geometry": geom, "value": float(d.mean()),
                            "lo": float(lo), "hi": float(hi)})
                    # G0 check: is the robustness gain the same in both geometries?
                    dl = boots[("lorentz", "soft", p)] - boots[("lorentz", "hard", p)]
                    de = boots[("euclidean", "soft", p)] - boots[("euclidean", "hard", p)]
                    dd = dl - de
                    lo, hi = np.percentile(dd, [2.5, 97.5])
                    geo_rows.append({
                        "dataset": ds, "family": fam, "metric": metric, "p": p,
                        "n": n, "quantity": "lorentz_minus_twin_of_ret_gap",
                        "geometry": "lorentz-euclidean", "value": float(dd.mean()),
                        "lo": float(lo), "hi": float(hi)})

    pd.DataFrame(rows).to_csv(rep / "gate_flip_d256_retention.csv", index=False)
    pd.DataFrame(geo_rows).to_csv(rep / "gate_flip_d256_retention_gap.csv", index=False)
    print(f"[done] {len(rows)} retention rows, {len(geo_rows)} gap rows -> {rep}")


if __name__ == "__main__":
    main()
