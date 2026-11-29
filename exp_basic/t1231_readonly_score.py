#!/usr/bin/env python
"""T123.1 -- re-score the published systems from cached pools, reading only.

No other script in this repository can reproduce the published CaST numbers
without overwriting a published file: every one of them goes through
`build_pool`, which creates directories and builds a missing pool, and writes its
own outputs over the registered ones. This script is the read-only form of that
computation.

What it does NOT do
  * it never calls `build_pool`; a pool is `np.load`-ed from an explicit path and
    a missing file is an error, not a reason to build;
  * it never searches weights. CaST's vector is read from `FINAL_CONFIG.json`
    and nothing else; the two comparison systems use the published constants
    named in `WEIGHT_SOURCES` below;
  * it writes only under `OUT_ROOT` (below) and refuses to overwrite a file.

The z-score and the hit rule are not re-implemented: they are `Cell._norm` and
`Cell.hits_at` of `t816_engine.py`, imported. `Cell` takes the loaded pool.

Sub-commands
  verify   recompute per-query hits for the published systems and compare them,
           query by query, with the published per-query columns; compare pooled
           means with `final_system_freeze.csv`; run a negative control (one
           weight moved by 0.1 must produce mismatches).
  loo      leave-one-feature-out: zero one feature weight at a time under the published
           vector, same pool, same mask; weights are NOT re-selected, so these
           numbers are not comparable with the re-selected ablations in the paper.
  geom     the same three systems on a second pool directory built
           with the other geometry; levels, paired per-query differences, and the
           number of seeds in which the difference is positive.
  geomci   intervals for `geom`, from its per-query file, with the bootstrap
           functions the published intervals were made with (imported).

    cd code_HyEm && python -B exp_basic/t1231_readonly_score.py verify \
        --out <a new directory under OUT_ROOT>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t816_engine import Cell  # noqa: E402  (the engine's own z-score and hit rule)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "code_HyEm" / "data_R1"
PUBLISHED_POOL = DATA / "p8_pool"
OUT_ROOT = ROOT / "reports" / "phase123"
FINAL_CONFIG = ROOT / "FINAL_CONFIG.json"

SUBSET = {"hpo": 20000, "do": 20000, "go": 60000}
DATASETS = ["hpo", "do", "go"]
PROTOCOLS = ["full", "edge_holdout", "inductive"]
SEEDS = [0, 1, 2, 3, 4]
DIM = 256
# FINAL_CONFIG names the two traversal features T_max / T_vote; the pool arrays
# and the engine call them T / V.
FEATURE_TO_CHANNEL = {"E": "E", "B": "B", "H": "H", "T_max": "T", "T_vote": "V"}
FEATURES = list(FEATURE_TO_CHANNEL)

# system -> (mask channels, published per-query file, column). The mask is the
# one the published run used for that system: a candidate takes part iff one
# of the system's own channels put it in the pool. T and V share the `inT`
# mask (t816_engine.Cell.__init__).
SYSTEMS = {
    "cast5": (("E", "B", "H", "T", "V"),
              "p8_channel/channel_perquery_pp_{proto}.csv", "cast5"),
    "cast3": (("E", "B", "H"),
              "p8_channel/channel_perquery_ppb_{proto}.csv", "cast3"),
    "structure": (("H",), "p8_cast4/cast4_perquery.csv", "structure__frozen"),
}
WEIGHT_SOURCES = {
    "cast5": "FINAL_CONFIG.json: weights[protocol]",
    "cast3": "reports/phase10/perprotocol_weights.csv: rows (protocol, cast3)",
    "structure": "w_H = 1 by definition (main-text Table `tab:main`, row label)",
}


def load_final_config() -> dict:
    return json.loads(FINAL_CONFIG.read_text(encoding="utf-8"))


def weights_for(system: str, proto: str, fc: dict) -> dict[str, float]:
    if system == "cast5":
        w = fc["weights"][proto]
        assert set(w) == set(FEATURES), f"unexpected feature set {sorted(w)}"
        return {FEATURE_TO_CHANNEL[k]: float(v) for k, v in w.items()}
    if system == "cast3":
        d = pd.read_csv(ROOT / "reports" / "phase10" / "perprotocol_weights.csv")
        g = d[(d.protocol == proto) & (d.system == "cast3")]
        assert len(g) == 1, f"{len(g)} cast3 rows for {proto}"
        r = g.iloc[0]
        assert float(r["T"]) == 0.0
        return {"E": float(r["E"]), "B": float(r["B"]), "H": float(r["H"])}
    if system == "structure":
        return {"H": 1.0}
    raise KeyError(system)


def pool_path(pool_dir: Path, ds: str, proto: str, s: int, geometry: str) -> Path:
    """Spelled out here rather than taken from t255's `cell()`, which reads a
    module constant for the geometry. The name is the published one."""
    return pool_dir / f"{ds}_n{SUBSET[ds]}_{geometry}_{proto}_d{DIM}_s{s}t{s}_test_bm25ov.npz"


def load_pool(p: Path) -> dict:
    """Same dict `build_pool` returns from its cache branch (t816_engine L175-177),
    without the branch that builds."""
    if not p.is_file():
        raise SystemExit(f"pool missing, and this script does not build: {p}")
    z = np.load(p, allow_pickle=True)
    return {k: z[k] for k in z.files if k != "meta"} | {"meta": json.loads(str(z["meta"]))}


def check_meta(P: dict, ds: str, proto: str, s: int, fc: dict, p: Path) -> None:
    m = P["meta"]
    want = [float(x) for x in fc["bm25_params"][proto][ds][f"seed{s}"]]
    got = [float(m["k1"]), float(m["b"])]
    if got != want:
        raise SystemExit(f"{p.name}: pool (k1, b) = {got}, FINAL_CONFIG says {want}")
    for k, v in (("dataset", ds), ("protocol", proto), ("seed", s), ("split", "test")):
        if m[k] != v:
            raise SystemExit(f"{p.name}: meta[{k}] = {m[k]!r}, expected {v!r}")


def cells(protocols, datasets=DATASETS, seeds=SEEDS):
    return [(ds, pr, s) for pr in protocols for ds in datasets for s in seeds]


def score_all(pool_dir: Path, geometry: str, protocols, systems, fc,
              weight_override=None) -> pd.DataFrame:
    """One row per (cell, query): qid, layer, answerable, one 0/1 column per system."""
    out = []
    for ds, pr, s in cells(protocols):
        p = pool_path(pool_dir, ds, pr, s, geometry)
        P = load_pool(p)
        check_meta(P, ds, pr, s, fc, p)
        cols = {}
        for name in systems:
            chs = SYSTEMS[name][0]
            w = (weight_override or {}).get((name, pr)) or weights_for(name, pr, fc)
            cols[name] = Cell(P, mask_channels=chs).hits_at(w)
        d = pd.DataFrame({"qid": P["qids"], "layer": P["layer"],
                          "answerable": np.asarray(P["answerable"], bool).astype(int),
                          **cols})
        d["dataset"], d["protocol"], d["seed"] = ds, pr, s
        assert d.qid.is_unique, f"{p.name}: duplicate qids"
        out.append(d)
    return pd.concat(out, ignore_index=True)


def published(system: str, protocols) -> pd.DataFrame:
    _, pat, col = SYSTEMS[system]
    fs = sorted({pat.format(proto=pr) for pr in protocols})
    d = pd.concat([pd.read_csv(DATA / f) for f in fs], ignore_index=True)
    d = d[d.protocol.isin(protocols)]
    return d[["qid", "dataset", "protocol", "seed", "answerable", "layer", col]].rename(
        columns={col: "published", "answerable": "answerable_pub", "layer": "layer_pub"})


KEY = ["dataset", "protocol", "seed", "qid"]


def compare(pq: pd.DataFrame, system: str, protocols) -> pd.DataFrame:
    pub = published(system, protocols)
    assert not pub.duplicated(KEY).any(), f"{system}: duplicate keys in the published file"
    m = pq[KEY + ["answerable", "layer", system]].merge(pub, on=KEY, how="outer",
                                                      indicator=True)
    rows = []
    for (pr, ds, s), g in m.groupby(["protocol", "dataset", "seed"], sort=False):
        both = g[g["_merge"] == "both"]
        rows.append({
            "system": system, "protocol": pr, "dataset": ds, "seed": int(s),
            "n_recomputed": int((g["_merge"] != "right_only").sum()),
            "n_published": int((g["_merge"] != "left_only").sum()),
            "only_recomputed": int((g["_merge"] == "left_only").sum()),
            "only_published": int((g["_merge"] == "right_only").sum()),
            "n_answerable": int(both["answerable"].sum()),
            "answerable_flag_differs": int((both["answerable"] != both["answerable_pub"]).sum()),
            "layer_differs": int((both["layer"].fillna("") != both["layer_pub"].fillna("")).sum()),
            "hit_differs": int((both[system] != both["published"]).sum()),
            "hit_differs_answerable": int(((both[system] != both["published"])
                                           & (both["answerable"] == 1)).sum()),
        })
    return pd.DataFrame(rows)


def out_dir(arg: str) -> Path:
    o = Path(arg).resolve()
    if OUT_ROOT.resolve() not in o.parents and o != OUT_ROOT.resolve():
        raise SystemExit(f"--out must be under {OUT_ROOT}, got {o}")
    o.mkdir(parents=True, exist_ok=True)
    return o


def write(df: pd.DataFrame, p: Path) -> None:
    if p.exists():
        raise SystemExit(f"{p} exists; this script does not overwrite")
    df.to_csv(p, index=False)
    print(f"[write] {p.relative_to(ROOT)} ({len(df)} rows)")


def pooled(pq: pd.DataFrame, col: str) -> pd.DataFrame:
    """Published aggregation ('level' rows): answerable queries of the
    five seeds pooled, then the mean."""
    g = pq[pq.answerable == 1].groupby(["protocol", "dataset"], sort=False)[col]
    return g.agg(value="mean", n="size").reset_index()


# --------------------------------------------------------------------------- #
def cmd_verify(a) -> int:
    fc = load_final_config()
    o = out_dir(a.out)
    systems = list(SYSTEMS)
    pq = score_all(a.pool_dir, "lorentz", PROTOCOLS, systems, fc)
    cmp_ = pd.concat([compare(pq, n, PROTOCOLS) for n in systems], ignore_index=True)
    write(cmp_, o / "a1_verify_cells.csv")

    # pooled means of CaST against the frozen table
    fz = pd.read_csv(ROOT / "reports" / "phase17" / "final_system_freeze.csv")
    lv = pooled(pq, "cast5")
    lv["ontology"] = lv.dataset.str.upper()
    lv = lv.merge(fz[["protocol", "ontology", "parent_hits10"]], on=["protocol", "ontology"],
                  how="outer", indicator=True)
    lv["abs_diff"] = (lv.value - lv.parent_hits10).abs()
    lv["same_at_4dp"] = lv.value.round(4) == lv.parent_hits10.round(4)
    write(lv.drop(columns=["ontology"]), o / "a1_verify_levels.csv")

    # negative control: the comparison must be able to tell a wrong vector apart
    neg_rows = []
    for feat in FEATURES:
        ov = {}
        for pr in PROTOCOLS:
            w = dict(weights_for("cast5", pr, fc))
            w[FEATURE_TO_CHANNEL[feat]] = round(w[FEATURE_TO_CHANNEL[feat]] + 0.1, 10)
            ov[("cast5", pr)] = w
        pqn = score_all(a.pool_dir, "lorentz", PROTOCOLS, ["cast5"], fc, weight_override=ov)
        c = compare(pqn, "cast5", PROTOCOLS)
        for pr, g in c.groupby("protocol", sort=False):
            neg_rows.append({"perturbed_feature": feat, "delta": 0.1, "protocol": pr,
                             "hit_differs": int(g.hit_differs.sum()),
                             "hit_differs_answerable": int(g.hit_differs_answerable.sum())})
    neg = pd.DataFrame(neg_rows)
    write(neg, o / "a1_verify_negative_control.csv")

    tot = cmp_.groupby("system")[["n_recomputed", "n_published", "only_recomputed",
                                  "only_published", "answerable_flag_differs",
                                  "layer_differs", "hit_differs"]].sum()
    print("\n=== per-query comparison, summed over the 45 cells ===")
    print(tot.to_string())
    print("\n=== CaST pooled means vs final_system_freeze.csv ===")
    print(lv[["protocol", "dataset", "n", "value", "parent_hits10", "abs_diff",
              "same_at_4dp"]].to_string(index=False))
    print("\n=== negative control (one weight + 0.1): mismatches ===")
    print(neg.pivot(index="perturbed_feature", columns="protocol",
                    values="hit_differs").to_string())
    bad = int(tot.loc["cast5", ["only_recomputed", "only_published",
                                "answerable_flag_differs", "hit_differs"]].sum())
    ok_levels = bool(lv.same_at_4dp.all() and (lv["_merge"] == "both").all())
    ok_neg = bool((neg.groupby("perturbed_feature").hit_differs.sum() > 0).any())
    print(f"\n[verify] cast5 per-query mismatches: {bad}; levels match: {ok_levels}; "
          f"negative control discriminates: {ok_neg}")
    return 0 if (bad == 0 and ok_levels and ok_neg) else 1


def cmd_loo(a) -> int:
    fc = load_final_config()
    o = out_dir(a.out)
    base = score_all(a.pool_dir, "lorentz", PROTOCOLS, ["cast5"], fc)
    rows = []
    for feat in FEATURES:
        ov = {}
        for pr in PROTOCOLS:
            w = dict(weights_for("cast5", pr, fc))
            w[FEATURE_TO_CHANNEL[feat]] = 0.0      # the others are left as published
            ov[("cast5", pr)] = w
        ab = score_all(a.pool_dir, "lorentz", PROTOCOLS, ["cast5"], fc, weight_override=ov)
        assert (ab[KEY].values == base[KEY].values).all()
        d = base[KEY + ["answerable"]].copy()
        d["full"], d["ablated"] = base["cast5"].values, ab["cast5"].values
        d = d[d.answerable == 1]
        for (pr, ds), g in d.groupby(["protocol", "dataset"], sort=False):
            per = g.groupby("seed").apply(lambda x: float((x.full - x.ablated).mean()))
            rows.append({
                "protocol": pr, "ontology": ds.upper(), "feature_zeroed": feat,
                "published_weight": fc["weights"][pr][feat],
                "n_queries": len(g), "full_system": g.full.mean(),
                "feature_zeroed_value": g.ablated.mean(),
                "drop": g.full.mean() - g.ablated.mean(),
                **{f"drop_seed{int(s)}": v for s, v in per.items()},
                "seeds_drop_positive": int((per > 0).sum()),
                "seeds_drop_zero": int((per == 0).sum()),
                "seeds_drop_negative": int((per < 0).sum()),
                "queries_changed": int((g.full != g.ablated).sum()),
                "regime": "published weights, one set to 0, NOT re-selected; same pool and mask",
            })
    df = pd.DataFrame(rows)
    write(df, o / "a3_leave_one_feature_out.csv")
    print(df.pivot_table(index=["protocol", "feature_zeroed"], columns="ontology",
                         values="drop", sort=False).round(4).to_string())
    return 0


def cmd_geom(a) -> int:
    fc = load_final_config()
    o = out_dir(a.out)
    protos = a.protocols
    systems = list(SYSTEMS)
    L = score_all(a.pool_dir, "lorentz", protos, systems, fc)
    Ee = score_all(a.other_pool_dir, "euclidean", protos, systems, fc)
    m = L.merge(Ee, on=KEY, how="outer", suffixes=("_lor", "_euc"), indicator=True)
    n_unpaired = int((m["_merge"] != "both").sum())
    flags = int((m.answerable_lor != m.answerable_euc).sum())
    layers = int((m.layer_lor.fillna("") != m.layer_euc.fillna("")).sum())
    print(f"[geom ] queries {len(m)}, unpaired {n_unpaired}, answerable flag differs "
          f"{flags}, layer differs {layers}")
    if n_unpaired or flags or layers:
        raise SystemExit("the two geometries do not pose the same query set; not paired")
    m = m[m.answerable_lor == 1]
    write(m[KEY + [f"{s}_{g}" for s in systems for g in ("lor", "euc")]],
          o / "a2_geometry_perquery.csv")
    rows = []
    for name in systems:
        for (pr, ds), g in m.groupby(["protocol", "dataset"], sort=False):
            d = g[f"{name}_euc"] - g[f"{name}_lor"]
            per = d.groupby(g.seed).mean()
            rows.append({
                "system": name, "protocol": pr, "ontology": ds.upper(), "n_queries": len(g),
                "lorentz": g[f"{name}_lor"].mean(), "euclidean": g[f"{name}_euc"].mean(),
                "euclidean_minus_lorentz": d.mean(),
                "queries_gained": int((d > 0).sum()), "queries_lost": int((d < 0).sum()),
                **{f"diff_seed{int(s)}": v for s, v in per.items()},
                "seeds_diff_positive": int((per > 0).sum()),
                "seeds_diff_negative": int((per < 0).sum()),
                "weights": WEIGHT_SOURCES[name] + "; not re-selected for the Euclidean pool",
            })
    df = pd.DataFrame(rows)
    write(df, o / "a2_geometry_levels.csv")
    print(df[["system", "protocol", "ontology", "n_queries", "lorentz", "euclidean",
              "euclidean_minus_lorentz", "seeds_diff_positive",
              "seeds_diff_negative"]].round(4).to_string(index=False))
    return 0


def cmd_geomci(a) -> int:
    """Intervals for the `geom` levels and paired differences, with the functions
    the published intervals were made with (the published run uses the same
    three): percentile bootstrap over the pooled answerable queries, 10,000
    resamples, seed 12345, the two geometries resampled jointly. Imported, not
    re-implemented; t251_routing has no import-time side effect and is already in
    the engine's import closure."""
    from t251_routing import bb_ci, bb_diff, block_bootstrap
    o = out_dir(a.out)
    m = pd.read_csv(a.perquery)
    rows = []
    for name in SYSTEMS:
        for (pr, ds), g in m.groupby(["protocol", "dataset"], sort=False):
            bb = block_bootstrap({"euc": g[f"{name}_euc"].values,
                                  "lor": g[f"{name}_lor"].values}, n_boot=10000)
            le, le_lo, le_hi = bb_ci(bb, "lor")
            eu, eu_lo, eu_hi = bb_ci(bb, "euc")
            d, d_lo, d_hi = bb_diff(bb, "euc", "lor")
            per = (g[f"{name}_euc"] - g[f"{name}_lor"]).groupby(g.seed).mean()
            rows.append({
                "system": name, "protocol": pr, "ontology": ds.upper(), "n_queries": len(g),
                "lorentz": le, "lorentz_lo": le_lo, "lorentz_hi": le_hi,
                "euclidean": eu, "euclidean_lo": eu_lo, "euclidean_hi": eu_hi,
                "euclidean_minus_lorentz": d, "diff_lo": d_lo, "diff_hi": d_hi,
                "interval_excludes_zero": bool(d_lo > 0 or d_hi < 0),
                "seeds_diff_positive": int((per > 0).sum()),
                "seeds_diff_negative": int((per < 0).sum()),
                "interval": "95% percentile bootstrap, pooled answerable queries, "
                            "n_boot=10000, seed=12345 (t251_routing.block_bootstrap)",
            })
    df = pd.DataFrame(rows)
    write(df, o / "a2_geometry_levels_ci.csv")
    print(df[["system", "protocol", "ontology", "lorentz", "euclidean",
              "euclidean_minus_lorentz", "diff_lo", "diff_hi", "interval_excludes_zero",
              "seeds_diff_positive", "seeds_diff_negative"]].round(4).to_string(index=False))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("verify", "loo", "geom"):
        p = sub.add_parser(name)
        p.add_argument("--pool-dir", type=Path, default=PUBLISHED_POOL,
                       help="directory holding the published (Lorentz) pools; read only")
        p.add_argument("--out", required=True, help="a directory under reports/phase123/")
        if name == "geom":
            p.add_argument("--other-pool-dir", type=Path, required=True,
                           help="directory holding the Euclidean pools; read only")
            p.add_argument("--protocols", nargs="*", default=["inductive", "full"])
    p = sub.add_parser("geomci")
    p.add_argument("--perquery", type=Path, required=True,
                   help="a2_geometry_perquery.csv written by `geom`")
    p.add_argument("--out", required=True, help="a directory under reports/phase123/")
    a = ap.parse_args()
    return {"verify": cmd_verify, "loo": cmd_loo, "geom": cmd_geom,
            "geomci": cmd_geomci}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
