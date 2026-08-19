#!/usr/bin/env python
"""Aggregate multi-seed results: mean +/- std, bootstrap CI, paired tests, LaTeX.

Phase 2B requires every claim entering the main text to rest on >= 3 seeds.
This consumes the tidy-long CSVs the Phase 2 tasks emit and produces both a
machine-readable aggregate and a `\\input`-able LaTeX fragment.

Numbered 17 rather than the 12 named in the instruction because 12-16 are
already taken (12_rescore_R1 ... 16_phase1_figs_R1).

Input contract: a tidy-long CSV with at least
    <group columns...>, seed, mean
and optionally `n`. Per-query CSVs are NOT the input here -- those feed the
bootstrap inside each seed. What varies across rows of the same group is the
seed, so the spread reported here is *seed* variance, which is exactly what
Phase 2B T2.14 asks to separate from within-seed sampling noise.

Two variance components are reported when both seed kinds are present:
  subset_seed  changes which nodes/queries exist (resampling the ontology)
  train_seed   changes initialisation and shuffling only
Their separation matters because only the second is "the same experiment
repeated"; the first also moves the evaluation set.

Usage:
  python scripts/17_aggregate_seeds.py \
      --input reports/phase2/multiseed_robustness.csv \
      --group_cols dataset geometry protocol dim method layer metric \
      --value_col mean --seed_col seed \
      --out_csv reports/phase2/multiseed_aggregate.csv \
      --out_tex reports/phase2/multiseed_aggregate.tex
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from hyem.eval.stats import bootstrap_ci, wilcoxon_signed_rank, holm_correction


def aggregate(df: pd.DataFrame, group_cols, value_col, seed_col,
              subset_seed_col=None, train_seed_col=None, n_boot=10000, seed=12345):
    rows = []
    for key, g in df.groupby(group_cols, dropna=False):
        vals = g[value_col].to_numpy(dtype=float)
        vals = vals[~np.isnan(vals)]
        if vals.size == 0:
            continue
        rec = dict(zip(group_cols if isinstance(group_cols, list) else [group_cols],
                       key if isinstance(key, tuple) else (key,)))
        rec["n_seeds"] = int(vals.size)
        rec["mean"] = float(vals.mean())
        # ddof=1 is the sample std; with n_seeds<2 it is undefined, report NaN
        rec["std"] = float(vals.std(ddof=1)) if vals.size > 1 else float("nan")
        # Bootstrap over seeds. With 3-5 seeds this interval is wide and should
        # be read as such -- it is not a substitute for more seeds.
        est = bootstrap_ci(vals, n_boot=n_boot, seed=seed)
        rec["ci_lo"], rec["ci_hi"] = est.lo, est.hi
        rec["min"], rec["max"] = float(vals.min()), float(vals.max())
        rec["spread"] = rec["max"] - rec["min"]

        for col, name in ((subset_seed_col, "subset_seed"), (train_seed_col, "train_seed")):
            if col and col in g.columns and g[col].nunique() > 1:
                # variance of the group means across levels of this seed kind
                rec[f"var_{name}"] = float(g.groupby(col)[value_col].mean().var(ddof=1))
            else:
                rec[f"var_{name}"] = float("nan")
        rows.append(rec)
    return pd.DataFrame(rows)


def paired_across_seeds(df, group_cols, contrast_col, a, b, value_col, seed_col,
                        n_boot=10000, seed=12345):
    """Paired comparison of two levels of `contrast_col`, pairing on seed."""
    others = [c for c in group_cols if c != contrast_col]
    out = []
    for key, g in df.groupby(others, dropna=False):
        pa = g[g[contrast_col] == a].set_index(seed_col)[value_col]
        pb = g[g[contrast_col] == b].set_index(seed_col)[value_col]
        common = pa.index.intersection(pb.index)
        if len(common) < 2:
            continue
        va, vb = pa.loc[common].to_numpy(float), pb.loc[common].to_numpy(float)
        d = va - vb
        est = bootstrap_ci(d, n_boot=n_boot, seed=seed)
        stat, p, nz = wilcoxon_signed_rank(va, vb)
        rec = dict(zip(others, key if isinstance(key, tuple) else (key,)))
        rec.update({
            "contrast": f"{a}_minus_{b}", "n_seeds": len(common),
            f"{a}_mean": float(va.mean()), f"{b}_mean": float(vb.mean()),
            "diff_mean": est.mean, "diff_lo": est.lo, "diff_hi": est.hi,
            "wilcoxon_p": p, "n_nonzero": nz,
        })
        out.append(rec)
    res = pd.DataFrame(out)
    if len(res):
        h = holm_correction(res["wilcoxon_p"].to_numpy())
        res["p_holm"] = h["p_adjusted"]
        res["reject_holm"] = h["reject"]
        # A two-sided signed-rank test on n seeds cannot return p below
        # 2/2^n, so with 5 seeds the floor is 0.0625 and NOTHING can reach
        # 0.05 however large the effect. Reporting "not significant across
        # seeds" from such a test would be an artefact of the test, not a
        # finding. Flag it so callers use the bootstrap CI instead; genuine
        # significance comes from the per-query tests within each seed.
        res["wilcoxon_p_floor"] = 2.0 / (2.0 ** res["n_seeds"])
        res["underpowered_by_construction"] = res["wilcoxon_p_floor"] > 0.05
    return res


def to_latex(agg: pd.DataFrame, group_cols, digits=3) -> str:
    """Emit a booktabs fragment with mean +/- std per cell."""
    cols = [c for c in group_cols if c in agg.columns]
    lines = ["% generated by scripts/17_aggregate_seeds.py -- do not edit by hand",
             "\\begin{tabular}{" + "l" * len(cols) + "r}",
             "\\toprule",
             " & ".join(cols + ["mean $\\pm$ std (n seeds)"]) + " \\\\",
             "\\midrule"]
    for _, r in agg.iterrows():
        cell = f"{r['mean']:.{digits}f}"
        if not np.isnan(r["std"]):
            cell += f" $\\pm$ {r['std']:.{digits}f}"
        cell += f" ({int(r['n_seeds'])})"
        lines.append(" & ".join([str(r[c]) for c in cols] + [cell]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--group_cols", nargs="+", required=True)
    ap.add_argument("--value_col", default="mean")
    ap.add_argument("--seed_col", default="seed")
    ap.add_argument("--subset_seed_col", default=None)
    ap.add_argument("--train_seed_col", default=None)
    ap.add_argument("--contrast_col", default=None,
                    help="column whose two levels to compare, pairing on seed")
    ap.add_argument("--contrast_a", default=None)
    ap.add_argument("--contrast_b", default=None)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--out_tex", default=None)
    ap.add_argument("--n_boot", type=int, default=10000)
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    missing = [c for c in args.group_cols + [args.value_col, args.seed_col] if c not in df.columns]
    if missing:
        raise SystemExit(f"input is missing required columns: {missing}\n"
                         f"available: {list(df.columns)}")

    agg = aggregate(df, args.group_cols, args.value_col, args.seed_col,
                    args.subset_seed_col, args.train_seed_col, n_boot=args.n_boot)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    agg.to_csv(args.out_csv, index=False)
    print(f"[agg] {len(agg)} groups -> {args.out_csv}")
    if agg["n_seeds"].min() < 3:
        print(f"[warn] some groups have < 3 seeds (min {int(agg['n_seeds'].min())}); "
              "Phase 2B requires >= 3 for any main-text claim")

    if args.contrast_col and args.contrast_a and args.contrast_b:
        tests = paired_across_seeds(df, args.group_cols, args.contrast_col,
                                    args.contrast_a, args.contrast_b,
                                    args.value_col, args.seed_col, n_boot=args.n_boot)
        p = args.out_csv.replace(".csv", "_tests.csv")
        tests.to_csv(p, index=False)
        print(f"[agg] {len(tests)} paired contrasts -> {p}")

    if args.out_tex:
        Path(args.out_tex).write_text(to_latex(agg, args.group_cols), encoding="utf-8")
        print(f"[agg] LaTeX fragment -> {args.out_tex}")


if __name__ == "__main__":
    main()
