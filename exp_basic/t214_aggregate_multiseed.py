#!/usr/bin/env python
"""T2.14 -- multi-seed robustness of the T2.13 verdict, and of M2's retention.

Two seeds are varied SEPARATELY, because they do different things:

  subset_seed  seeds the BFS subset sample in 01_build_subset.py. Changing it
               changes WHICH CONCEPTS EXIST, hence the graph, the splits, the
               held-out edges and the queries. This is the resampling that a
               reviewer means by "is your result specific to your 5k slice?".
  train_seed   seeds initialisation / negative sampling / batch shuffling in
               04, 05, 06 only. The data are byte-identical across the arm.

Arms:  subset arm = (s, 0) for s in 0..4      train arm = (0, t) for t in 0..4
(0,0) belongs to both, so there are 9 distinct runs per cell.

Three questions, all answered on the same run set:

  Q1 (S3 / branch rule)  lorentz - euclidean-twin at method in {no_gate, soft},
                         d in {32, 256}, both datasets, all three protocols. The
                         PRE-REGISTERED decision cell is inductive / d=256 /
                         hyem_soft / layer=all / QH_parent_hits10.
  Q2 (M2 retention)      the d32->d256 gain under holdout / inductive as a
                         fraction of the gain under full. GO_NOGO.md reports a
                         60.3%-96.4% spread over four cells from ONE seed; this
                         asks how much of that spread is seed variance.
  Q3 (stability)         the branch assignment per seed config, and the
                         pre-registered fallback: ANY genuine instability => G0.

STATISTICAL ROUTE (this is load-bearing, read it before touching the verdict).
A two-sided Wilcoxon signed-rank test on n paired samples cannot return a
p-value below 2/2^n. With 5 seeds the floor is 0.0625, so a test that pairs
lorentz vs euclidean ON SEED can NEVER reach p<0.05 however large and consistent
the effect is. Deciding G0/G1/G2 from such a test would return G0 mechanically
and make the whole control vacuous.

So the branch rule is evaluated as follows, and NOT otherwise:
  * significance comes from the PER-QUERY paired tests computed WITHIN each seed
    (n = 400-500 Q-H queries per cell -- real power), Holm-corrected over the
    2-test primary family inside that seed;
  * robustness comes from the CONSISTENCY of that per-seed verdict, and of the
    sign and magnitude of the effect, across the 9 seed configurations;
  * seed-level spread is summarised by mean +/- std and a bootstrap CI over
    seeds, never by a seed-level p-value.
A seed-level paired Wilcoxon IS emitted (via scripts/17_aggregate_seeds.py) for
completeness, but every such row carries `wilcoxon_p_floor` and
`underpowered_by_construction`, and nothing keys off it.

Outputs (under --out_dir):
  multiseed_robustness.csv   tidy long. `scope` = per_seed | agg_subset |
                             agg_train | agg_all. Per-seed rows carry
                             subset_seed / train_seed / seed_arm; aggregate rows
                             carry mean, std, bootstrap CI over seeds, spread,
                             and the two variance components.
  multiseed_seedlevel_tests.csv  seed-level paired contrasts, flagged
                             underpowered-by-construction.
  t214_verdict.json          branch per seed config, stability, final verdict.
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hyem.eval.stats import holm_correction, paired_bootstrap_diff, wilcoxon_signed_rank

from t213_aggregate_gproto import (GEOMS, LAYERS, METRICS, PRIMARY, PROTOCOLS,
                                   _paired, collect, verdict)

HEAD_METHODS = ["hyem_no_gate", "hyem_soft"]
KEY_DIMS = [32, 256]


# --------------------------------------------------------------------------- #
# per-seed quantities
# --------------------------------------------------------------------------- #
def seed_quantities(per_query, ctx, sseed, tseed):
    """All scalar quantities T2.14 tracks, for one seed configuration."""
    rows, prim = [], []
    for ds in sorted(ctx):
        ans = ctx[ds]["answerable"]

        # ---- Q1: geometry contrasts ----------------------------------------
        for proto, dim, method in product(PROTOCOLS, KEY_DIMS, HEAD_METHODS):
            a = per_query.get((ds, "lorentz", proto, dim, method))
            b = per_query.get((ds, "euclidean", proto, dim, method))
            if a is None or b is None:
                continue
            for lay, (mname, col) in product(LAYERS, METRICS.items()):
                r = _paired(a, b, col, lay, ans)
                if r is None:
                    continue
                rec = {"quantity": "geom_diff", "dataset": ds, "protocol": proto,
                       "dim": dim, "method": method, "layer": lay, "metric": mname,
                       "geometry": "lorentz-euclidean", "query_set": "inductive_eval",
                       "subset_seed": sseed, "train_seed": tseed,
                       "value": r["diff_mean"], "lo": r["diff_lo"], "hi": r["diff_hi"],
                       "p_value": r["p_value"], "n": r["n"],
                       "mean_lorentz": r["mean_a"], "mean_euclidean": r["mean_b"]}
                rows.append(rec)
                if (proto == PRIMARY["protocol"] and dim == PRIMARY["dim"]
                        and method == PRIMARY["method"] and lay == PRIMARY["layer"]
                        and mname == PRIMARY["metric"]):
                    prim.append(rec)

        # ---- raw level per arm ---------------------------------------------
        for geom, proto, dim, method in product(
                GEOMS, PROTOCOLS, KEY_DIMS, HEAD_METHODS + ["euclid_text"]):
            qh = per_query.get((ds, geom, proto, dim, method))
            if qh is None:
                continue
            sel = qh[qh.index.isin(ans)]
            for lay, (mname, col) in product(LAYERS, METRICS.items()):
                v = sel if lay == "all" else sel[sel["layer"] == lay]
                if not len(v):
                    continue
                rows.append({"quantity": "level", "dataset": ds, "protocol": proto,
                             "dim": dim, "method": method, "layer": lay, "metric": mname,
                             "geometry": geom, "query_set": "inductive_eval",
                             "subset_seed": sseed, "train_seed": tseed,
                             "value": float(v[col].mean()), "n": int(len(v))})

        # ---- Q1b: gain over euclid_text ------------------------------------
        for geom, proto, dim, method in product(GEOMS, PROTOCOLS, KEY_DIMS, HEAD_METHODS):
            a = per_query.get((ds, geom, proto, dim, method))
            ref = per_query.get((ds, geom, proto, dim, "euclid_text"))
            if a is None or ref is None:
                continue
            for lay, (mname, col) in product(LAYERS, METRICS.items()):
                r = _paired(a, ref, col, lay, ans)
                if r is None:
                    continue
                rows.append({"quantity": "vs_text", "dataset": ds, "protocol": proto,
                             "dim": dim, "method": method, "layer": lay, "metric": mname,
                             "geometry": geom, "query_set": "inductive_eval",
                             "subset_seed": sseed, "train_seed": tseed,
                             "value": r["diff_mean"], "lo": r["diff_lo"], "hi": r["diff_hi"],
                             "p_value": r["p_value"], "n": r["n"]})

        # ---- Q2: M2 capacity gain and its retention -------------------------
        # Both query sets, because GO_NOGO.md's headline 60.3%-96.4% spread is
        # the `all_qh` reading (unanswerable queries scored 0), while the
        # cross-protocol-comparable reading is `inductive_eval`. Decomposing the
        # reported spread requires reproducing the reported query set.
        for qset, restrict in (("all_qh", None), ("inductive_eval", ans)):
            for geom, method in product(GEOMS, HEAD_METHODS):
                gains = {}
                for proto in PROTOCOLS:
                    hi = per_query.get((ds, geom, proto, 256, method))
                    lo = per_query.get((ds, geom, proto, 32, method))
                    if hi is None or lo is None:
                        continue
                    r = _paired(hi, lo, "hits10", "all", restrict)
                    if r is None:
                        continue
                    gains[proto] = r
                    rows.append({"quantity": "capacity_gain", "dataset": ds, "protocol": proto,
                                 "dim": -1, "method": method, "layer": "all",
                                 "query_set": qset,
                                 "metric": "QH_parent_hits10", "geometry": geom,
                                 "subset_seed": sseed, "train_seed": tseed,
                                 "value": r["diff_mean"], "lo": r["diff_lo"], "hi": r["diff_hi"],
                                 "p_value": r["p_value"], "n": r["n"]})
                base = gains.get("full", {}).get("diff_mean")
                if base:
                    for proto, r in gains.items():
                        rows.append({"quantity": "retention", "dataset": ds, "protocol": proto,
                                     "dim": -1, "method": method, "layer": "all",
                                     "query_set": qset,
                                     "metric": "QH_parent_hits10", "geometry": geom,
                                     "subset_seed": sseed, "train_seed": tseed,
                                     "value": float(r["diff_mean"] / base), "n": r["n"]})
    return rows, prim


def branch_from_primary(prim_rows):
    """Pre-registered rule applied to ONE seed config's primary family (2 tests)."""
    if not prim_rows:
        return None
    df = pd.DataFrame(prim_rows)
    if set(df["dataset"]) != {"hpo", "do"}:
        # An incomplete seed config must not be silently scored as G0.
        return {"branch": "INCOMPLETE", "sig_positive_datasets": [],
                "per_dataset": {}, "datasets_present": sorted(set(df["dataset"]))}
    h = holm_correction(df["p_value"].values)
    df["p_holm"] = h["p_adjusted"]
    df["reject"] = h["reject"]
    sig_pos = sorted(df.loc[df["reject"] & (df["value"] > 0), "dataset"].tolist())
    branch = "G1" if len(sig_pos) == 2 else ("G2" if len(sig_pos) == 1 else "G0")
    return {"branch": branch, "sig_positive_datasets": sig_pos,
            "per_dataset": {r["dataset"]: {"diff": float(r["value"]),
                                           "lo": float(r["lo"]), "hi": float(r["hi"]),
                                           "p_holm": float(r["p_holm"]),
                                           "significant": bool(r["reject"]),
                                           "mean_lorentz": float(r["mean_lorentz"]),
                                           "mean_euclidean": float(r["mean_euclidean"]),
                                           "n": int(r["n"])}
                            for _, r in df.iterrows()}}


# --------------------------------------------------------------------------- #
def _load_s17():
    """scripts/17_aggregate_seeds.py -- module name starts with a digit."""
    import importlib.util
    p = Path(__file__).resolve().parents[1] / "scripts" / "17_aggregate_seeds.py"
    spec = importlib.util.spec_from_file_location("s17", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GROUP_KEYS = ["quantity", "dataset", "protocol", "dim", "method", "layer",
              "metric", "geometry", "query_set"]


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """mean +/- std + bootstrap CI over seeds, per arm, via 17_aggregate_seeds.

    Three scopes, because the two seeds are not interchangeable:
      agg_subset  (s,0) s=0..4 -- data resampled, training seed held at 0
      agg_train   (0,t) t=0..4 -- data fixed, only init/shuffling resampled
      agg_all     all 9 configs
    `std` inside agg_subset and agg_train ARE the two variance components; the
    ratio is written out as var_frac_subset_seed.
    """
    s17 = _load_s17()
    arms = {"agg_subset": df[df.train_seed == 0],
            "agg_train": df[df.subset_seed == 0],
            "agg_all": df}
    out = []
    for scope, sub in arms.items():
        if not len(sub):
            continue
        a = s17.aggregate(sub, GROUP_KEYS, "mean", "seed_config",
                          subset_seed_col="subset_seed", train_seed_col="train_seed")
        a["scope"] = scope
        out.append(a)
    agg = pd.concat(out, ignore_index=True)

    piv = agg.pivot_table(index=GROUP_KEYS, columns="scope", values="std", dropna=False)
    piv = piv.rename(columns={"agg_subset": "std_subset_seed", "agg_train": "std_train_seed"})
    for c in ("std_subset_seed", "std_train_seed"):
        if c not in piv:
            piv[c] = np.nan
    piv = piv[["std_subset_seed", "std_train_seed"]].reset_index()
    denom = piv.std_subset_seed ** 2 + piv.std_train_seed ** 2
    piv["var_frac_subset_seed"] = np.where(denom > 0, (piv.std_subset_seed ** 2) / denom, np.nan)
    return agg.merge(piv, on=GROUP_KEYS, how="left")


def seedlevel_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Seed-level paired lorentz vs euclidean, on the `level` quantity.

    Emitted for completeness ONLY. With 5 seeds a two-sided signed-rank test
    bottoms out at p = 2/2^5 = 0.0625, so its p-value cannot reach 0.05 and is
    marked `underpowered_by_construction`. The bootstrap CI of the paired
    per-seed difference (diff_lo, diff_hi) is the statistic to read here; the
    branch rule itself uses the per-query tests inside each seed instead.
    """
    s17 = _load_s17()
    lev = df[df["quantity"] == "level"].copy()
    if not len(lev):
        return pd.DataFrame()
    out = []
    for scope, sub in (("agg_subset", lev[lev.train_seed == 0]),
                       ("agg_train", lev[lev.subset_seed == 0]),
                       ("agg_all", lev)):
        if not len(sub):
            continue
        t = s17.paired_across_seeds(sub, GROUP_KEYS, "geometry", "lorentz", "euclidean",
                                    "mean", "seed_config")
        if len(t):
            t["scope"] = scope
            out.append(t)
    if not out:
        return pd.DataFrame()
    res = pd.concat(out, ignore_index=True)
    res["primary_statistic"] = "diff_mean with bootstrap CI over seeds"
    res["note"] = ("seed-level Wilcoxon is underpowered by construction "
                   "(floor = 2/2^n_seeds); significance comes from the "
                   "per-query tests within each seed")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gproto_root", default="data_R1/gproto")
    ap.add_argument("--out_dir", default="../reports/phase2")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()

    gp, out = Path(args.gproto_root), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    configs = sorted({(s, 0) for s in args.seeds} | {(0, t) for t in args.seeds})
    all_rows, branches = [], {}
    for sseed, tseed in configs:
        per_query, ctx = collect(gp, sseed, tseed)
        if not per_query:
            print(f"  [miss] s{sseed}t{tseed}: no runs")
            continue
        rows, prim = seed_quantities(per_query, ctx, sseed, tseed)
        all_rows += rows
        b = branch_from_primary(prim)
        branches[f"s{sseed}t{tseed}"] = b
        print(f"  s{sseed}t{tseed}: {len(rows)} rows, branch={b['branch'] if b else 'n/a'}")

    df = pd.DataFrame(all_rows)
    df["scope"] = "per_seed"
    # `mean` is the value column 17_aggregate_seeds.py expects; `seed_config`
    # is the pairing key (a seed here is a (subset_seed, train_seed) pair).
    df["mean"] = df["value"]
    df["seed_config"] = ("s" + df.subset_seed.astype(str) + "t" + df.train_seed.astype(str))
    df["seed_arm"] = np.where((df.subset_seed == 0) & (df.train_seed == 0), "both",
                              np.where(df.train_seed == 0, "subset", "train"))
    agg = aggregate(df)
    tidy = pd.concat([df, agg], ignore_index=True)
    tidy.to_csv(out / "multiseed_robustness.csv", index=False)
    print(f"wrote {len(tidy)} rows -> {out/'multiseed_robustness.csv'}")

    slt = seedlevel_tests(df)
    if len(slt):
        slt.to_csv(out / "multiseed_seedlevel_tests.csv", index=False)
        n_up = int(slt["underpowered_by_construction"].sum())
        print(f"wrote {len(slt)} rows -> {out/'multiseed_seedlevel_tests.csv'} "
              f"({n_up} flagged underpowered_by_construction; "
              f"floor = 2/2^n_seeds = {slt['wilcoxon_p_floor'].max():.4f})")

    # ---- stability of the branch assignment ---------------------------------
    obs = {k: v["branch"] for k, v in branches.items() if v}
    subset_arm = {k: v for k, v in obs.items() if k.endswith("t0")}
    train_arm = {k: v for k, v in obs.items() if k.startswith("s0")}
    # INCOMPLETE is a missing-run marker, not a branch. It must not be allowed
    # to masquerade as disagreement and trigger the G0 fallback -- that would
    # turn an unfinished matrix into a scientific conclusion.
    incomplete = sorted(k for k, b in obs.items() if b == "INCOMPLETE")
    scored = {k: b for k, b in obs.items() if b != "INCOMPLETE"}
    uniq = sorted(set(scored.values()))
    complete = (not incomplete) and len(scored) > 0
    stable = complete and len(uniq) == 1
    final = uniq[0] if stable else ("G0" if complete else "INCOMPLETE")
    v = {
        "pre_registered_cell": PRIMARY,
        "rule": ("G1 iff significantly positive on BOTH datasets; G2 iff on exactly one; "
                 "else G0. If the assignment is not stable across seeds, fall back to G0 "
                 "(geometry-neutral) -- the conservative direction."),
        "significance_route": ("per-query paired bootstrap + Wilcoxon WITHIN each seed "
                               "(n = 400-500 Q-H queries), Holm over the 2-test primary "
                               "family inside that seed; cross-seed evidence is the "
                               "CONSISTENCY of that verdict plus mean +/- std of the "
                               "effect. NO seed-level p-value is used, because a "
                               "5-sample two-sided signed-rank test has a p floor of "
                               "2/2^5 = 0.0625 and could never reach 0.05."),
        "branch_per_seed_config": obs,
        "subset_seed_arm": subset_arm, "train_seed_arm": train_arm,
        "distinct_branches": uniq, "stable": stable,
        "n_seed_configs_scored": len(scored),
        "incomplete_seed_configs": incomplete, "complete": complete,
        "fallback_applied": complete and (not stable),
        "final_branch": final,
        "detail": branches,
    }
    # seed-level summary of the decisive contrast
    p = agg[(agg.quantity == "geom_diff") & (agg.protocol == PRIMARY["protocol"])
            & (agg.dim == PRIMARY["dim"]) & (agg.method == PRIMARY["method"])
            & (agg.layer == PRIMARY["layer"]) & (agg.metric == PRIMARY["metric"])]
    v["decisive_contrast_across_seeds"] = json.loads(
        p[["dataset", "scope", "n_seeds", "mean", "std", "min", "max", "ci_lo", "ci_hi",
           "std_subset_seed", "std_train_seed",
           "var_frac_subset_seed"]].to_json(orient="records"))
    (out / "t214_verdict.json").write_text(json.dumps(v, indent=2))
    print(json.dumps({k: v[k] for k in
                      ("branch_per_seed_config", "distinct_branches", "stable",
                       "fallback_applied", "final_branch")}, indent=2))


if __name__ == "__main__":
    main()
