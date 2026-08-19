#!/usr/bin/env python
"""T2.6.1 -- is the main result "structure adds hierarchy" or just "fusion"?

Arms (all on the SAME cells, the same 5-seed diagonal T2.5.4/T2.5.1 used):

  bm25               BM25 alone, k1/b tuned on val
  euclid_text        dense text alone            (= alpha 0, unchanged definition)
  bm25_dense_const   dense + BM25, weight on val  <- the control
  alpha_const        dense + structure, weight on val   (T2.5.1's headline arm)
  triple_const       dense + BM25 + structure, two weights on val

Pools are the union of the participating rankers' top-200, z-score fusion, the
same 11-point weight grid everywhere. The existing T2.5.1 cache supplies
C_E u C_H with its s_E / s_H; this script only *extends* it with BM25's pool and
computes the missing s_E / s_H for the added candidates with the same code path
(dot product / geometry distance on the adapted query), so the shared part is
bit-identical to what T2.5.1 scored rather than a re-derivation of it.

Outputs: reports/phase2_6/fusion_*.csv, data_R1/fusion/.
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
from t251_routing import bb_ci, bb_diff, block_bootstrap
from t255_seeds5_routing import (DIM, GEOM, SUBSET, cell, get_cache, get_index,
                                 run_of)
from t261_bm25 import B_GRID, K1_GRID, L_B, BM25, analyze, node_to_text

from hyem.eval.candidates import _zscore
from hyem.eval.stats import holm_correction, wilcoxon_signed_rank
from hyem.models.adapter import build_adapter
from hyem.models.geometry import to_many_distance_fn

OUT = Path("CAST_ROOT/reports/phase2_6")
FUS = REPO / "data_R1" / "fusion"
DATASETS = ["hpo", "do", "go"]
PROTOCOLS = ["inductive", "full"]
SEEDS = [0, 1, 2, 3, 4]
WGRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.0]
ANC_K, TOPK = 10, 10
SYSTEMS = ["euclid_text", "bm25", "bm25_dense_const", "alpha_const", "triple_const"]
LAYERS = ["ALL", "L-sub", "L-part", "L-zero"]


# --------------------------------------------------------------------------- #
def bm25_for(ds, proto, s):
    """One BM25 index per (dataset, protocol, subset seed) -- it depends on the
    node set and the allowed universe, neither of which sees the training seed."""
    FUS.mkdir(parents=True, exist_ok=True)
    run = run_of(ds, proto, s, s)
    nodes = [json.loads(l) for l in open(run / "nodes.jsonl", encoding="utf-8")]
    node_ids = [l.strip() for l in open(run / "node_ids.txt", encoding="utf-8") if l.strip()]
    by_id = {n["id"]: n for n in nodes}
    texts = [node_to_text(by_id[i], "label_def_1syn") for i in node_ids]
    allowed = None
    ap = run / "index_allowed_nodes.npy"
    if ap.exists():
        allowed = np.load(ap).astype(np.int64)
    return BM25(texts, allowed=allowed), texts


def extend_cache(ds, proto, s, split, bm, k1, b):
    """Existing pool (C_E u C_H) plus BM25's top-L_B, with every score filled in.

    Returns per query: cand ids, s_E, s_H, s_B, and the three membership masks.
    """
    cache, side = get_cache(ds, proto, s, s, split)
    run = run_of(ds, proto, s, s)
    e_nodes = np.load(run / "emb_nodes.npy").astype(np.float32)
    u_nodes = np.load(run / "u_hyem.npy").astype(np.float32)
    node_ids = cache.node_ids
    id2idx = {n: i for i, n in enumerate(node_ids)}

    acfg = json.loads((run / "train_adapter_config.json").read_text(encoding="utf-8"))
    ad = build_adapter(str(acfg.get("adapter_type", "linear")), e_nodes.shape[1],
                       u_nodes.shape[1], hidden_dim=int(acfg.get("mlp_hidden_dim", 128)),
                       dropout=float(acfg.get("mlp_dropout", 0.0)))
    ad.load_state_dict(torch.load(run / "adapter_hyem.pt", map_location="cpu"))
    ad.eval()
    dist = to_many_distance_fn(str(acfg.get("geometry", "lorentz")))

    items = {q["qid"]: q for q in load_split(run, split) if q["type"] == "QH"}
    out = {}
    for i, qid in enumerate(cache.qids):
        cand, sE, sH, inE, inH = cache.slice(i)
        q = items[qid]
        e_q = np.asarray(q["e_q"], dtype=np.float32)
        sc = bm.scores(analyze(side[qid].get("text", "")), k1, b)
        focus = side[qid].get("focus")
        ex = id2idx.get(focus) if focus is not None else None
        cb = bm.topk(sc, L_B, exclude=ex)

        new = np.setdiff1d(cb, cand, assume_unique=False)
        if new.size:
            with torch.no_grad():
                u_q = ad(torch.tensor(e_q)).numpy().astype(np.float32)
            sE_new = (e_nodes[new] @ e_q).astype(np.float32)
            sH_new = (-dist(torch.tensor(u_q), torch.tensor(u_nodes[new]))
                      .numpy()).astype(np.float32)
            allc = np.concatenate([cand, new])
            allE = np.concatenate([sE, sE_new])
            allH = np.concatenate([sH, sH_new])
            aInE = np.concatenate([inE, np.zeros(new.size, bool)])
            aInH = np.concatenate([inH, np.zeros(new.size, bool)])
        else:
            allc, allE, allH, aInE, aInH = cand, sE, sH, inE, inH
        inB = np.isin(allc, cb)
        out[qid] = {"cand": allc, "sE": allE, "sH": allH, "sB": sc[allc],
                    "inE": aInE, "inH": aInH, "inB": inB}
    return out, cache, side, node_ids


# --------------------------------------------------------------------------- #
def rank_of(P, node_ids, mode, w1=0.0, w2=0.0):
    """Top-TOPK node ids for one query under one system."""
    if mode == "bm25":
        m = P["inB"]
        if not m.any():
            return []
        c, sc = P["cand"][m], P["sB"][m]
        order = np.argsort(-sc, kind="stable")[:TOPK]
        return [node_ids[int(c[j])] for j in order]
    if mode == "dense_struct":
        m = P["inE"] | P["inH"]
        z = w1 * _zscore(P["sH"][m]) + (1 - w1) * _zscore(P["sE"][m])
    elif mode == "dense_bm25":
        m = P["inE"] | P["inB"]
        z = w1 * _zscore(P["sB"][m]) + (1 - w1) * _zscore(P["sE"][m])
    elif mode == "triple":
        m = P["inE"] | P["inH"] | P["inB"]
        z = (w1 * _zscore(P["sH"][m]) + w2 * _zscore(P["sB"][m])
             + (1 - w1 - w2) * _zscore(P["sE"][m]))
    else:
        raise ValueError(mode)
    if not m.any():
        return []
    c = P["cand"][m]
    order = np.argsort(-z, kind="stable")[:TOPK]
    return [node_ids[int(c[j])] for j in order]


def metrics(ranked, side):
    """Same definitions as t251_routing.records."""
    rows = []
    for qid, r in ranked.items():
        sd = side[qid]
        gt, anc = set(sd["pos"]), set(sd["anc"])
        rr = 0.0
        for i, x in enumerate(r):
            if x in gt:
                rr = 1.0 / (i + 1)
                break
        pred = set(r[:ANC_K])
        tp, fp, fn = len(pred & anc), len(pred - anc), len(anc - pred)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        rows.append({"qid": qid, "rr": rr, "hits1": float(rr == 1.0),
                     "hits5": float(rr >= 1 / 5), "hits10": float(rr >= 1 / 10),
                     "anc_f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0,
                     "anc_tp": tp, "anc_fp": fp, "anc_fn": fn})
    return pd.DataFrame(rows).set_index("qid")


def h10(P, node_ids, side, qsel, mode, w1=0.0, w2=0.0):
    """Vector of Hits@10 over `qsel`, the quantity every selection maximises."""
    v = np.empty(len(qsel))
    for i, q in enumerate(qsel):
        r = rank_of(P[q], node_ids, mode, w1, w2)
        gt = set(side[q]["pos"])
        v[i] = float(any(x in gt for x in r[:10]))
    return v


# --------------------------------------------------------------------------- #
def run_cell(ds, proto, s, log=print):
    bm, _ = bm25_for(ds, proto, s)
    run = run_of(ds, proto, s, s)
    ans_va = answerable_qids(run, load_split(run, "val", with_emb=False))
    ans_te = answerable_qids(run, load_split(run, "test", with_emb=False))

    # ---------- val: (k1, b) and the weights, two selection modes ------------
    grid = {}
    for k1 in K1_GRID:
        for b in B_GRID:
            P, cache, side, node_ids = extend_cache(ds, proto, s, "val", bm, k1, b)
            qsel = [q for q in cache.qids if q in ans_va]
            solo = float(h10(P, node_ids, side, qsel, "bm25").mean())
            fus = [float(h10(P, node_ids, side, qsel, "dense_bm25", w).mean()) for w in WGRID]
            grid[(k1, b)] = {"solo": solo, "fusion": fus}
            log(f"[val ] {ds} {proto} s{s} k1={k1} b={b} bm25={solo:.4f} "
                f"best_fusion={max(fus):.4f}@w={WGRID[int(np.argmax(fus))]:g}")

    k1_solo, b_solo = max(grid, key=lambda kb: grid[kb]["solo"])
    (k1_j, b_j) = max(grid, key=lambda kb: max(grid[kb]["fusion"]))
    w_frozen = WGRID[int(np.argmax(grid[(k1_solo, b_solo)]["fusion"]))]
    w_joint = WGRID[int(np.argmax(grid[(k1_j, b_j)]["fusion"]))]
    take_joint = max(grid[(k1_j, b_j)]["fusion"]) > max(grid[(k1_solo, b_solo)]["fusion"])
    k1_f, b_f, w_f = (k1_j, b_j, w_joint) if take_joint else (k1_solo, b_solo, w_frozen)

    # structure weight and the triple weights, on the *fusion* BM25 params
    P, cache, side, node_ids = extend_cache(ds, proto, s, "val", bm, k1_f, b_f)
    qsel = [q for q in cache.qids if q in ans_va]
    a_grid = [float(h10(P, node_ids, side, qsel, "dense_struct", a).mean()) for a in WGRID]
    alpha_c = WGRID[int(np.argmax(a_grid))]
    best_t = (-1.0, 0.0, 0.0)
    for a in WGRID:
        for bw in WGRID:
            if a + bw > 1.0:
                continue
            g = float(h10(P, node_ids, side, qsel, "triple", a, bw).mean())
            if g > best_t[0]:
                best_t = (g, a, bw)
    _, t_a, t_b = best_t

    H = {"k1_solo": k1_solo, "b_solo": b_solo, "k1_fusion": k1_f, "b_fusion": b_f,
         "w_bm25": w_f, "selection": "joint" if take_joint else "frozen",
         "alpha_const": alpha_c, "triple_alpha": t_a, "triple_beta": t_b,
         "val_bm25_solo": grid[(k1_solo, b_solo)]["solo"],
         "val_bm25_default": grid[(1.5, 0.75)]["solo"],
         "val_fusion_frozen": max(grid[(k1_solo, b_solo)]["fusion"]),
         "val_fusion_joint": max(grid[(k1_j, b_j)]["fusion"])}

    # ---------- test ---------------------------------------------------------
    Pte, cte, ste, node_ids = extend_cache(ds, proto, s, "test", bm, k1_f, b_f)
    Psolo = Pte if (k1_solo, b_solo) == (k1_f, b_f) else \
        extend_cache(ds, proto, s, "test", bm, k1_solo, b_solo)[0]

    ranked = {
        "euclid_text": {q: rank_of(Pte[q], node_ids, "dense_struct", 0.0) for q in cte.qids},
        "bm25": {q: rank_of(Psolo[q], node_ids, "bm25") for q in cte.qids},
        "bm25_dense_const": {q: rank_of(Pte[q], node_ids, "dense_bm25", w_f) for q in cte.qids},
        "alpha_const": {q: rank_of(Pte[q], node_ids, "dense_struct", alpha_c) for q in cte.qids},
        "triple_const": {q: rank_of(Pte[q], node_ids, "triple", t_a, t_b) for q in cte.qids},
    }
    recs = {k: metrics(v, ste) for k, v in ranked.items()}

    # strata, from the run's own labels under the pre-registered adaptive rule
    nm = node_meta(run)
    sws = stopword_sets(nm["id2name"], ADAPTIVE_THRESHOLD)
    items = [q for q in load_split(run, "test", with_emb=False) if q["type"] == "QH"]
    lay = layer_maps(run, items, nm["id2name"], sws)["adaptive"]

    return {"recs": recs, "qids": list(cte.qids), "layer": lay, "answerable": ans_te,
            "H": H, "bm25_config": bm.config}


# --------------------------------------------------------------------------- #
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
                    print(f"[skip ] {ds} {proto} s{s}: no cell")
                    continue
                r = run_cell(ds, proto, s)
                STORE[(ds, proto, s)] = r
                idx = [q for q in r["qids"] if q in r["answerable"]]
                m = {k: float(r["recs"][k].loc[idx, "hits10"].mean()) for k in SYSTEMS}
                SEL.append({"dataset": ds, "protocol": proto, "seed": s,
                            **r["H"], "n_eval": len(idx),
                            **{f"test_{k}": m[k] for k in SYSTEMS},
                            "bm25_n_retrievable": r["bm25_config"]["n_retrievable"],
                            "bm25_vocab": r["bm25_config"]["vocab"],
                            "bm25_avgdl": r["bm25_config"]["avgdl"]})
                print(f"[cell ] {ds} {proto} s{s} k1={r['H']['k1_fusion']} b={r['H']['b_fusion']} "
                      f"w={r['H']['w_bm25']:g} a*={r['H']['alpha_const']:g} "
                      f"3=({r['H']['triple_alpha']:g},{r['H']['triple_beta']:g}) | " +
                      " ".join(f"{k}={m[k]:.4f}" for k in SYSTEMS))
                pd.DataFrame(SEL).to_csv(OUT / f"fusion_selection{args.tag}.csv", index=False)

    # ------------------------------ aggregation ---------------------------- #
    rows = []
    CONTRASTS = [("alpha_const", "bm25_dense_const"), ("triple_const", "bm25_dense_const"),
                 ("bm25_dense_const", "euclid_text"), ("alpha_const", "euclid_text"),
                 ("triple_const", "euclid_text"), ("triple_const", "alpha_const"),
                 ("bm25", "euclid_text")]
    for qset in ("inductive_eval", "all_qh"):
        for ds in args.datasets:
            for proto in args.protocols:
                ks = sorted([k for k in STORE if k[0] == ds and k[1] == proto])
                if not ks:
                    continue
                for layer in LAYERS:
                    pooled = {s_: [] for s_ in SYSTEMS}
                    per_cell = {c: [] for c in CONTRASTS}
                    for k in ks:
                        r = STORE[k]
                        idx = [q for q in r["qids"]
                               if (qset == "all_qh" or q in r["answerable"])
                               and (layer == "ALL" or r["layer"].get(q) == layer)]
                        if not idx:
                            continue
                        for s_ in SYSTEMS:
                            pooled[s_].append(r["recs"][s_].loc[idx, "hits10"].values)
                        for (a, b) in CONTRASTS:
                            va = r["recs"][a].loc[idx, "hits10"].values
                            vb = r["recs"][b].loc[idx, "hits10"].values
                            _, p, _ = wilcoxon_signed_rank(va, vb)
                            per_cell[(a, b)].append({"seed": k[2], "n": len(idx),
                                                     "diff": float((va - vb).mean()),
                                                     "p_value": p})
                    if not per_cell[CONTRASTS[0]]:
                        continue
                    bb = block_bootstrap({s_: np.concatenate(v) for s_, v in pooled.items()},
                                         n_boot=args.n_boot)
                    for s_ in SYSTEMS:
                        mm, lo, hi = bb_ci(bb, s_)
                        rows.append({"section": "level", "query_set": qset, "dataset": ds,
                                     "protocol": proto, "layer": layer, "system": s_,
                                     "n": int(bb["n"]), "value": mm, "lo": lo, "hi": hi,
                                     "n_cells": len(ks)})
                    for (a, b) in CONTRASTS:
                        d = np.array([x["diff"] for x in per_cell[(a, b)]])
                        pv = np.array([x["p_value"] for x in per_cell[(a, b)]])
                        h = holm_correction(pv)
                        mm, lo, hi = bb_diff(bb, a, b)
                        rows.append({
                            "section": "contrast", "query_set": qset, "dataset": ds,
                            "protocol": proto, "layer": layer, "system": f"{a}-{b}",
                            "n": int(bb["n"]), "value": mm, "lo": lo, "hi": hi,
                            "n_cells": len(d), "mean_over_cells": float(d.mean()),
                            "std_over_cells": float(d.std(ddof=1)) if len(d) > 1 else np.nan,
                            "n_positive": int((d > 0).sum()),
                            "n_cells_holm_reject": int(h["reject"].sum()),
                            "per_cell": ";".join(f"s{x['seed']}={x['diff']:+.4f}"
                                                 for x in per_cell[(a, b)]),
                        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"fusion_control{args.tag}.csv", index=False)
    print(f"[write] fusion_control{args.tag}.csv  {len(df)} rows")

    # per-query dump for the figure and for any later re-analysis
    dump = []
    for (ds, proto, s), r in STORE.items():
        for q in r["qids"]:
            dump.append({"dataset": ds, "protocol": proto, "seed": s, "qid": q,
                         "layer": r["layer"].get(q),
                         "answerable": int(q in r["answerable"]),
                         **{k: float(r["recs"][k].loc[q, "hits10"]) for k in SYSTEMS}})
    pd.DataFrame(dump).to_csv(OUT / f"fusion_perquery{args.tag}.csv", index=False)
    print(f"[write] fusion_perquery{args.tag}.csv  {len(dump)} rows")


if __name__ == "__main__":
    main()
