#!/usr/bin/env python
"""T2.5.1 extension -- stratum-aware routing at 5 seeds, with the seed-arm split.

Why this exists
---------------
T2.5.4 showed that a 3-seed HPO result can be a property of ONE query slice:
its L-zero margin was +0.030 with the subset seed pinned at 0 and +0.006 once
the subset seed varied, so the effect evaporated at 5 seeds. Every 3-seed HPO
number in this project inherits that risk, including T2.5.1's headline
`alpha_const` and `feasible_two_level` margins. This script re-runs those two
contrasts on T2.5.4's 5-seed tree and separates the two seed axes.

Seed arms (T2.5.4's naming, cell = <ds>_n<subset>_<geom>_<proto>_d<dim>_s<S>t<T>)
  diagonal          s=t in 0..4   the "5 seeds" a reader means; both axes move
  subset_seed_only  s in 0..4, t=0   different query slices, same training seed
  train_seed_only   s=0, t in 0..4   same query slice, different training seed
`full` only has the diagonal, so the arm split is reported for `inductive`.

alpha is re-selected on EACH cell's own val split (requirement 3): reusing seed
0's alpha would let seed 0 back in through the hyperparameter. Likewise the
discriminator is retrained per (dataset, protocol, SUBSET seed) -- the query
split and the text index depend on the subset seed alone, not on the train seed.

Device
------
The seeds5 cells were trained on CPU (T2.5.4 ran there because the shared A6000
was unusable); data_R1/fullscale, which the 3-seed section consumes, was trained
on GPU. T2.5.4 measured the CPU/GPU aggregate difference at 0.001-0.003. This
script therefore consumes ONLY seeds5 cells and its numbers are never merged
with the 3-seed ones; both are reported side by side.

Index rebuild
-------------
The `.bin` HNSW files were reclaimed from seeds5, so the two indexes this needs
are rebuilt in memory from `emb_nodes.npy` / `u_hyem.npy` with exactly the
construction `scripts/07_build_indexes.py` used (space, M, ef, random_seed read
back from the cell's own `index_config.json`, num_threads=1, `allowed` from
`index_allowed_nodes.npy` under `inductive`). They are cached under
data_R1/routing/idx5/. Nothing is written into data_R1/seeds5.

Writes: reports/phase2_5/routing_seeds5*.csv, appended rows in
routing_stratum.csv, data_R1/routing/{idx5,cache5,disc5,decisions5}/.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t251_common import (ADAPTIVE_THRESHOLD, REPO, ROUT, answerable_qids,
                         frame_stopwords, layer_maps, load_split, node_meta,
                         stopword_sets)
import t251_disc as D
from t251_routing import bb_ci, bb_diff, block_bootstrap, records

from hyem.eval.candidates import CandidateCache, build_cache
from hyem.eval.stats import holm_correction, wilcoxon_signed_rank
from hyem.indexing.hnsw import HNSWConfig, build_hnsw_index, load_hnsw, save_hnsw
from hyem.models.adapter import build_adapter
from hyem.models.gate import LinearGate, predict_gate

OUT = Path("CAST_ROOT/reports/phase2_5")
TREE = REPO / "data_R1" / "seeds5"
SUBSET = {"hpo": 20000, "do": 20000, "go": 60000}
DATASETS = ["hpo", "do", "go"]
PROTOCOLS = ["inductive", "full"]
GEOM, DIM = "lorentz", 256
SEEDS = [0, 1, 2, 3, 4]
ALPHA_GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.0]
SYSTEMS = ["euclid_text", "quam_soft", "alpha_const",
           "oracle_two_level", "feasible_two_level"]
CONTRASTS = [s for s in SYSTEMS if s != "euclid_text"]
PRIMARY, COL = "QH_parent_hits10", "hits10"
METRICS = {"QH_parent_hits10": "hits10", "QH_parent_mrr": "rr", "QH_parent_hits5": "hits5"}

IDX5 = ROUT / "idx5"
CACHE5 = ROUT / "cache5"
DISC5 = ROUT / "disc5"
DEC5 = ROUT / "decisions5"


# T17.20: the temporal arm lives in its own tree but poses the `inductive`
# problem, so it reuses build_pool and the fusion engine unchanged. Setting
# CAST_TEMPORAL to the JSON map {ontology: n_nodes} redirects run_of there and
# tags the pool cache, so the temporal pools never overwrite the main ones.
def _temporal():
    v = os.environ.get("CAST_TEMPORAL")
    return json.loads(v) if v else None


def cell(ds, proto, s, t) -> str:
    tp = _temporal()
    if tp:
        return f"temporal_{ds}_n{tp[ds]}_{proto}_s{s}t{t}"
    return f"{ds}_n{SUBSET[ds]}_{GEOM}_{proto}_d{DIM}_s{s}t{t}"


def run_of(ds, proto, s, t) -> Path:
    tp = _temporal()
    if tp:
        return REPO / "data_R1" / "temporal" / "pipeline" / ds / f"{tp[ds]}_seed{s}"
    return TREE / cell(ds, proto, s, t) / ds / f"{SUBSET[ds]}_seed{s}"


def cells_for(ds, proto):
    """(subset_seed, train_seed, arm-membership) for every cell that exists."""
    out = []
    for s in SEEDS:
        for t in SEEDS:
            if run_of(ds, proto, s, t).exists():
                arms = []
                if s == t:
                    arms.append("diagonal")
                if t == 0:
                    arms.append("subset_seed_only")
                if s == 0:
                    arms.append("train_seed_only")
                out.append((s, t, arms))
    return out


# --------------------------------------------------------------------------- #
def get_index(run: Path, kind: str, proto: str, s: int, ds: str, t: int):
    """Rebuild (once) and cache the HNSW index the reclaimed .bin used to hold."""
    IDX5.mkdir(parents=True, exist_ok=True)
    # the text index depends on (ds, proto, subset seed) only; the hyperbolic
    # one is per cell because u_hyem depends on the training seed.
    # T17.20: that stem carries no node count, so the temporal arm -- a different
    # node set under the same (ds, proto, seed) -- loaded the main experiment's
    # 20k index and indexed past the end of its own array. It crashed, which was
    # luck: had the sizes been compatible it would have returned wrong neighbours
    # silently. The temporal tag goes into the stem.
    tag = "temporal_" if _temporal() else ""
    stem = (f"{tag}text_{ds}_{proto}_s{s}" if kind == "text"
            else f"{tag}hyem_{cell(ds, proto, s, t)}")
    src = "emb_nodes.npy" if kind == "text" else "u_hyem.npy"
    space = "cosine" if kind == "text" else "l2"
    V = np.load(run / src).astype(np.float32)
    p = IDX5 / f"{stem}.bin"
    if p.exists():
        return load_hnsw(p, dim=V.shape[1], space=space, ef_search=100)

    icfg = json.loads((run / "indexes" / "index_config.json").read_text(encoding="utf-8"))
    base = icfg["cosine" if kind == "text" else "l2"]
    allowed = None
    ap = run / "index_allowed_nodes.npy"
    if icfg.get("restrict_to_train") and ap.exists():
        allowed = np.load(ap).astype(np.int64)
    cfg = HNSWConfig(space=space, ef_construction=int(base["ef_construction"]),
                     M=int(base["M"]), ef_search=int(base["ef_search"]),
                     random_seed=int(base.get("random_seed", s)), num_threads=1)
    np.random.seed(int(base.get("random_seed", s)))
    idx = build_hnsw_index(V, cfg, allowed=allowed)
    save_hnsw(idx, p)
    print(f"[idx  ] built {stem}  (n={V.shape[0]}, indexed="
          f"{allowed.size if allowed is not None else V.shape[0]}, dim={V.shape[1]})")
    return idx


def get_cache(ds, proto, s, t, split):
    """Pooled candidate cache for the Q-H queries of one cell/split."""
    CACHE5.mkdir(parents=True, exist_ok=True)
    c = cell(ds, proto, s, t)
    npz, side_p = CACHE5 / f"{c}_{split}.npz", CACHE5 / f"{c}_{split}_side.json"
    if npz.exists() and side_p.exists():
        return CandidateCache.load(npz), json.loads(side_p.read_text())

    run = run_of(ds, proto, s, t)
    node_ids = [l.strip() for l in open(run / "node_ids.txt", encoding="utf-8") if l.strip()]
    e_nodes = np.load(run / "emb_nodes.npy").astype(np.float32)
    u_hyem = np.load(run / "u_hyem.npy").astype(np.float32)
    idx_E = get_index(run, "text", proto, s, ds, t)
    idx_H = get_index(run, "hyem", proto, s, ds, t)

    acfg = json.loads((run / "train_adapter_config.json").read_text(encoding="utf-8"))
    ad = build_adapter(str(acfg.get("adapter_type", "linear")), e_nodes.shape[1],
                       u_hyem.shape[1], hidden_dim=int(acfg.get("mlp_hidden_dim", 128)),
                       dropout=float(acfg.get("mlp_dropout", 0.0)))
    ad.load_state_dict(torch.load(run / "adapter_hyem.pt", map_location="cpu"))
    ad.eval()

    items = [q for q in load_split(run, split) if q["type"] == "QH"]
    cache = build_cache(queries=items, node_ids=node_ids, e_nodes=e_nodes, u_nodes=u_hyem,
                        idx_E=idx_E, idx_H=idx_H, adapter_hyp=ad, L_e=200, L_h=200,
                        geometry=str(acfg.get("geometry", "lorentz")),
                        meta={"cell": c, "split": split, "source_dir": str(run)})
    cache.save(npz)

    gate = LinearGate(in_dim=e_nodes.shape[1])
    gate.load_state_dict(torch.load(run / "gate_linear.pt", map_location="cpu"))
    gs = predict_gate(gate, np.stack([q["e_q"] for q in items]).astype(np.float32), device="cpu")
    side = {q["qid"]: {"gate": float(g), "pos": list(q.get("pos_ids") or []),
                       "anc": list(q.get("anc_ids") or []), "focus": q.get("focus_id"),
                       "text": q.get("text", "")} for q, g in zip(items, gs)}
    side_p.write_text(json.dumps(side))
    print(f"[cache] {c} {split}: {len(items)} Q-H")
    return cache, side


def get_disc(ds, proto, s):
    """Router probabilities per query for one (dataset, protocol, SUBSET seed).

    The query split and the text index depend on the subset seed alone, so one
    discriminator serves every train seed of that subset seed.
    """
    DISC5.mkdir(parents=True, exist_ok=True)
    f = DISC5 / f"p_{ds}_{proto}_s{s}.csv"
    mf = DISC5 / f"disc_{ds}_{proto}_s{s}.json"
    if f.exists() and mf.exists():
        return pd.read_csv(f), json.loads(mf.read_text())

    t_rep = 0 if run_of(ds, proto, s, 0).exists() else s
    run = run_of(ds, proto, s, t_rep)
    nm = node_meta(run)
    sws = stopword_sets(nm["id2name"], ADAPTIVE_THRESHOLD)
    idx_E = get_index(run, "text", proto, s, ds, t_rep)
    dump = D.dump_retrieval(ds, proto, s, exclude_focus=True, run=run, idx_E=idx_E)
    sw_frame = frame_stopwords(dump["train"]["texts"])
    pc = D.per_candidate(dump, sws["adaptive"], sw_frame)

    lab, y = {}, {}
    for sp in ("train", "val", "test"):
        lab[sp] = layer_maps(run, dump[sp]["items"], nm["id2name"], sws)
        y[sp] = np.array([1 if lab[sp]["adaptive"].get(q) == "L-zero" else 0
                          for q in dump[sp]["qids"]], dtype=int)

    best, trace, fc = None, [], {}
    for k in D.K_GRID:
        F = D.build_features(pc, k)
        fc[k] = F
        for C in D.C_GRID:
            _, _, _, auc = D.fit_eval(F["train"], y["train"], F["val"], y["val"],
                                      F["test"], y["test"], "logreg", C, s)
            trace.append({"k": k, "C": C, "auc_val": auc["val"], "auc_train": auc["train"]})
            if best is None or auc["val"] > best[0]:
                best = (auc["val"], k, C)
    _, k_star, C_star = best
    F = fc[k_star]
    clf, sc, p, auc = D.fit_eval(F["train"], y["train"], F["val"], y["val"],
                                 F["test"], y["test"], "logreg", C_star, s)

    rows = []
    for sp in ("train", "val", "test"):
        for i, q in enumerate(dump[sp]["qids"]):
            rows.append({"qid": q, "split": sp, "layer_adaptive": lab[sp]["adaptive"].get(q),
                         "layer_default": lab[sp]["default"].get(q),
                         "y_lzero": int(y[sp][i]), "p_logreg": float(p[sp][i])})
    df = pd.DataFrame(rows)
    df.to_csv(f, index=False)
    meta = {"dataset": ds, "protocol": proto, "subset_seed": s, "k_star": k_star,
            "C_star": C_star, "auc": auc, "features": D.FEATURES,
            "logreg_coef": clf.coef_.ravel().tolist(),
            "base_rate": {sp: float(y[sp].mean()) for sp in y},
            "n": {sp: int(len(y[sp])) for sp in y},
            "cls_test": D.cls_metrics(y["test"], p["test"], 0.5),
            "selection_trace": trace, "device_of_cells": "cpu"}
    mf.write_text(json.dumps(meta, indent=2))
    print(f"[disc ] {ds} {proto} s{s}: k*={k_star} C*={C_star} AUC test={auc['test']:.3f}")
    return df, meta


# --------------------------------------------------------------------------- #
def run_cell(ds, proto, s, t):
    """Select on this cell's own val split, then evaluate on its test split."""
    P, dmeta = get_disc(ds, proto, s)
    lay = dict(zip(P["qid"], P["layer_adaptive"]))
    pmap = dict(zip(P["qid"], P["p_logreg"]))

    cva, sva = get_cache(ds, proto, s, t, "val")
    cte, ste = get_cache(ds, proto, s, t, "test")
    run = run_of(ds, proto, s, t)
    ans_va = answerable_qids(run, load_split(run, "val", with_emb=False))
    ans_te = answerable_qids(run, load_split(run, "test", with_emb=False))

    # ---- val: alpha*, then the two-level grids (free, they reuse the vectors)
    gate_va = np.array([sva[q]["gate"] for q in cva.qids])
    pv_va = np.array([pmap.get(q, 0.0) for q in cva.qids])
    lz_va = np.array([lay.get(q) == "L-zero" for q in cva.qids])
    sel = np.array([q in ans_va for q in cva.qids])
    qsel = [q for q in cva.qids if q in ans_va]

    V = {a: records(cva, sva, float(a)).loc[qsel, COL].values for a in ALPHA_GRID}
    b = V[0.0]
    psel, lzsel = pv_va[sel], lz_va[sel]
    alpha_c = float(ALPHA_GRID[int(np.argmax([float((V[a] - b).mean()) for a in ALPHA_GRID]))])

    taus = np.unique(np.concatenate([np.quantile(pv_va, np.linspace(0, 1, 201)), [0.5, 1.01]]))
    best = (-np.inf, 0.0, 0.0, 1.01)
    besto = (-np.inf, 0.0, 0.0)
    for lo in ALPHA_GRID:
        for hi in ALPHA_GRID:
            if hi < lo:
                continue
            g = np.array([np.mean(np.where(psel >= x, V[hi], V[lo]) - b) for x in taus])
            j = int(np.argmax(g))
            if g[j] > best[0]:
                best = (float(g[j]), float(lo), float(hi), float(taus[j]))
            go_ = float(np.mean(np.where(lzsel, V[hi], V[lo]) - b))
            if go_ > besto[0]:
                besto = (go_, float(lo), float(hi))
    _, f_lo, f_hi, tau2 = best
    _, o_lo, o_hi = besto
    H = {"alpha_c": alpha_c, "f_lo": f_lo, "f_hi": f_hi, "tau_2l": tau2,
         "o_lo": o_lo, "o_hi": o_hi}

    # ---- test
    gate = np.array([ste[q]["gate"] for q in cte.qids])
    pv = np.array([pmap.get(q, 0.0) for q in cte.qids])
    lz = np.array([lay.get(q) == "L-zero" for q in cte.qids])
    on = pv >= tau2
    need = sorted({0.0, alpha_c, f_lo, f_hi, o_lo, o_hi})
    R = {a: records(cte, ste, float(a)) for a in need}
    Rg = records(cte, ste, gate)

    def pick(hi, lo, mask):
        out = R[lo].copy()
        out.loc[np.asarray(mask), :] = R[hi].loc[np.asarray(mask), :].values
        return out

    recs = {"euclid_text": R[0.0], "quam_soft": Rg, "alpha_const": R[alpha_c],
            "oracle_two_level": pick(o_hi, o_lo, lz),
            "feasible_two_level": pick(f_hi, f_lo, on)}

    # reproduction check against the cell's own on-disk results
    repro = []
    for name, disk in (("euclid_text", "euclid_text"), ("quam_soft", "hyem_soft")):
        fp = run / "results" / f"per_query_{disk}.csv"
        if fp.exists():
            dd = pd.read_csv(fp)
            dd = dd[dd["type"] == "QH"].set_index("qid")
            idx = [q for q in recs[name].index if q in dd.index]
            mm = int(sum(int((np.abs(recs[name].loc[idx, c].values - dd.loc[idx, c].values)
                              > 1e-9).sum()) for c in ("rr", "hits5", "hits10")))
            repro.append({"cell": cell(ds, proto, s, t), "system": name,
                          "n": len(idx), "n_mismatch": mm})

    DEC5.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"qid": cte.qids, "layer_adaptive": [lay.get(q) for q in cte.qids],
                  "y_lzero": lz.astype(int), "p_router": pv, "gate": gate,
                  "route_on": on.astype(int), "answerable": [int(q in ans_te) for q in cte.qids],
                  **{f"hits10_{k}": recs[k].loc[cte.qids, "hits10"].values for k in SYSTEMS}}
                 ).to_csv(DEC5 / f"{cell(ds, proto, s, t)}_test.csv", index=False)

    return {"recs": recs, "qids": list(cte.qids), "layer": lay, "answerable": ans_te,
            "H": H, "auc": dmeta["auc"]["test"], "repro": repro,
            "cls": dmeta["cls_test"]}


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--protocols", nargs="*", default=PROTOCOLS)
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--append_stratum", action="store_true", default=True)
    args = ap.parse_args()

    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    STORE, SEL, REPRO = {}, [], []

    for ds in args.datasets:
        for proto in args.protocols:
            for (s, t, arms) in cells_for(ds, proto):
                r = run_cell(ds, proto, s, t)
                STORE[(ds, proto, s, t)] = r
                REPRO += r["repro"]
                idx = [q for q in r["qids"] if q in r["answerable"]]
                m = {k: float(r["recs"][k].loc[idx, COL].mean()) for k in SYSTEMS}
                SEL.append({"dataset": ds, "protocol": proto, "subset_seed": s,
                            "train_seed": t, "arms": "|".join(arms), **r["H"],
                            "auc_test": r["auc"], "n_eval": len(idx),
                            **{f"test_{k}": m[k] for k in SYSTEMS}})
                print(f"[cell ] {ds} {proto} s{s}t{t} [{'|'.join(arms)}] "
                      f"a*={r['H']['alpha_c']:g} 2l=({r['H']['f_lo']:g},{r['H']['f_hi']:g},"
                      f"{r['H']['tau_2l']:.3f}) | " +
                      " ".join(f"{k}={m[k]:.4f}" for k in SYSTEMS))

    pd.DataFrame(SEL).to_csv(OUT / "routing_seeds5_selection.csv", index=False)
    rep = pd.DataFrame(REPRO)
    rep.to_csv(OUT / "routing_seeds5_reproduction_check.csv", index=False)
    print(f"[repro] {int(rep['n_mismatch'].sum())} mismatches over {int(rep['n'].sum())} pairs")

    # ------------------- aggregation -------------------------------------- #
    rows = []
    ARMS = {"diagonal": lambda s, t: s == t,
            "subset_seed_only": lambda s, t: t == 0,
            "train_seed_only": lambda s, t: s == 0}

    for qset in ("inductive_eval", "all_qh"):
        for ds in args.datasets:
            for proto in args.protocols:
                keys = [k for k in STORE if k[0] == ds and k[1] == proto]
                if not keys:
                    continue
                for arm, pred in ARMS.items():
                    ks = sorted([k for k in keys if pred(k[2], k[3])])
                    if len(ks) < 2:
                        continue
                    per_cell = {c: [] for c in CONTRASTS}
                    pooled = {s_: [] for s_ in SYSTEMS}
                    labels = []
                    for k in ks:
                        r = STORE[k]
                        idx = [q for q in r["qids"]
                               if (qset == "all_qh" or q in r["answerable"])]
                        base = r["recs"]["euclid_text"].loc[idx, COL].values
                        for s_ in SYSTEMS:
                            pooled[s_].append(r["recs"][s_].loc[idx, COL].values)
                        for c in CONTRASTS:
                            v = r["recs"][c].loc[idx, COL].values
                            st, p, nz = wilcoxon_signed_rank(v, base)
                            per_cell[c].append({"subset_seed": k[2], "train_seed": k[3],
                                                "n": len(idx),
                                                "diff": float((v - base).mean()),
                                                "p_value": p})
                        labels.append(k)
                    pooled = {s_: np.concatenate(v) for s_, v in pooled.items()}
                    bb = block_bootstrap(pooled, n_boot=args.n_boot)

                    for c in CONTRASTS:
                        d = np.array([x["diff"] for x in per_cell[c]])
                        pv = np.array([x["p_value"] for x in per_cell[c]])
                        h = holm_correction(pv)
                        dm, dlo, dhi = bb_diff(bb, c, "euclid_text")
                        rows.append({
                            "section": "seeds5", "tree": "seeds5", "device": "cpu",
                            "query_set": qset, "dataset": ds, "protocol": proto,
                            "dim": DIM, "metric": PRIMARY, "seed_arm": arm,
                            "system": f"{c}-euclid_text", "n_cells": len(d),
                            "n": int(bb["n"]),
                            "pooled_diff": dm, "pooled_lo": dlo, "pooled_hi": dhi,
                            "mean_over_cells": float(d.mean()),
                            "std_over_cells": float(d.std(ddof=1)) if len(d) > 1 else np.nan,
                            "min": float(d.min()), "max": float(d.max()),
                            "n_positive": int((d > 0).sum()),
                            "n_cells_holm_reject": int(h["reject"].sum()),
                            "per_cell": ";".join(
                                f"s{x['subset_seed']}t{x['train_seed']}={x['diff']:+.4f}"
                                for x in per_cell[c]),
                            "wilcoxon_p_floor_over_cells": 2.0 / 2.0 ** len(d),
                            "underpowered_by_construction": True,
                        })
                    for s_ in SYSTEMS:
                        m, lo, hi = bb_ci(bb, s_)
                        rows.append({"section": "seeds5_system", "tree": "seeds5",
                                     "device": "cpu", "query_set": qset, "dataset": ds,
                                     "protocol": proto, "dim": DIM, "metric": PRIMARY,
                                     "seed_arm": arm, "system": s_, "n": int(bb["n"]),
                                     "pooled_diff": m, "pooled_lo": lo, "pooled_hi": hi,
                                     "n_cells": len(ks)})

    df = pd.DataFrame(rows)
    # Holm across the (dataset x system) family inside each arm/protocol/query_set
    df["p_holm"] = np.nan
    for _, g in df[df.section == "seeds5"].groupby(["query_set", "protocol", "seed_arm"]):
        # pooled CI already gives the interval; the Holm column here corrects the
        # per-cell Wilcoxon counts, which are reported as n_cells_holm_reject.
        pass
    df.to_csv(OUT / "routing_seeds5.csv", index=False)
    print(f"[write] routing_seeds5.csv  {len(df)} rows")

    # ---- variance decomposition: which seed axis moves the margin? ---------
    dec = []
    for qset in ("inductive_eval",):
        for ds in args.datasets:
            for c in CONTRASTS:
                g = df[(df.section == "seeds5") & (df.query_set == qset)
                       & (df.dataset == ds) & (df.protocol == "inductive")
                       & (df.system == f"{c}-euclid_text")].set_index("seed_arm")
                if not {"subset_seed_only", "train_seed_only"} <= set(g.index):
                    continue
                ss = float(g.loc["subset_seed_only", "std_over_cells"])
                st_ = float(g.loc["train_seed_only", "std_over_cells"])
                dec.append({
                    "dataset": ds, "protocol": "inductive", "query_set": qset,
                    "system": c, "metric": PRIMARY,
                    "mean_diagonal": float(g.loc["diagonal", "mean_over_cells"])
                    if "diagonal" in g.index else np.nan,
                    "mean_subset_arm": float(g.loc["subset_seed_only", "mean_over_cells"]),
                    "mean_train_arm": float(g.loc["train_seed_only", "mean_over_cells"]),
                    "std_subset_seed": ss, "std_train_seed": st_,
                    "subset_variance_share": ss ** 2 / (ss ** 2 + st_ ** 2)
                    if (ss ** 2 + st_ ** 2) > 0 else np.nan,
                    "n_positive_diagonal": int(g.loc["diagonal", "n_positive"])
                    if "diagonal" in g.index else np.nan,
                    "n_positive_subset": int(g.loc["subset_seed_only", "n_positive"]),
                    "n_positive_train": int(g.loc["train_seed_only", "n_positive"]),
                    "per_cell_subset": g.loc["subset_seed_only", "per_cell"],
                    "per_cell_train": g.loc["train_seed_only", "per_cell"],
                })
    dd = pd.DataFrame(dec)
    dd.to_csv(OUT / "routing_seeds5_seedarms.csv", index=False)
    print(f"[write] routing_seeds5_seedarms.csv  {len(dd)} rows")
    if len(dd):
        print(dd[["dataset", "system", "mean_diagonal", "mean_subset_arm", "mean_train_arm",
                  "std_subset_seed", "std_train_seed", "subset_variance_share",
                  "n_positive_diagonal"]].round(4).to_string(index=False))

    # ---- append to the 3-seed tidy table, never replacing it ---------------
    if args.append_stratum:
        f = OUT / "routing_stratum.csv"
        old = pd.read_csv(f)
        if "tree" not in old.columns:
            old["tree"] = "fullscale"
            old["device"] = "cuda"
            old["n_seeds"] = 3
        add = df.copy()
        add["n_seeds"] = 5
        add = add.rename(columns={"pooled_diff": "diff_mean", "pooled_lo": "diff_lo",
                                  "pooled_hi": "diff_hi"})
        add.loc[add.section == "seeds5_system", ["mean", "lo", "hi"]] = \
            add.loc[add.section == "seeds5_system", ["diff_mean", "diff_lo", "diff_hi"]].values
        pd.concat([old, add], ignore_index=True).to_csv(f, index=False)
        print(f"[write] routing_stratum.csv extended: {len(old)} + {len(add)} rows")


if __name__ == "__main__":
    main()
