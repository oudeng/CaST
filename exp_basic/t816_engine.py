#!/usr/bin/env python
"""Phase 8 Block B -- the four-channel pooled-candidate engine.

One module because T8.16 (CaST-4), T8.17 (weight freezing / LOO), T8.19
(standard fusion baselines) and T8.20 (candidate-source ablation) all re-rank
the SAME candidate pool under different rules. Building the pool is the
expensive part; everything after it is numpy on flat arrays.

Channels
--------
  E  dense text        cos(e_q, e_v)                        (HNSW top-200)
  B  BM25              Okapi over tau(v) = label+def+1syn    (top-200)
  H  structure         -d_geom(adapter(e_q), u_v)            (HNSW top-200)
  T  traversal         see below                             (top-200)

The traversal channel (T8.16)
-----------------------------
Stage 1 ranks concepts by exact dense similarity over the retrievable universe;
let TOP be its top `STAGE1_K`. For a candidate v,

    s_T(v) = max { sim(q, c) : c in TOP and v in parents_obs(c) },  else 0

i.e. "the strongest query-concept match for which v is a known parent".
Two deliberate choices, both of which the Block A data motivate:

  * `max`, not `sum`. Summing would reward parents with many children in TOP,
    and Block A showed exactly that confound is live: a query-independent
    baseline that returns the ten most frequent parents already scores 0.324 on
    DO. `max` makes s_T a similarity, on the same scale as s_E, and carries no
    degree prior.
  * dense stage 1, not BM25. The lexical stage 1 is stronger under `full`
    (0.984 vs 0.953) but weaker exactly where this channel has to earn its
    place: on L-zero under `inductive` it gets 0.335 against dense's 0.468.
    The lexical variant is available via `stage1="lex"` as a sensitivity.

`parents_obs` is the adjacency the protocol allows a system to see: edges.csv
under `full`, edges_train.csv (holdout-filtered) otherwise. parents.json is the
FULL graph and is hard-linked into every cell, so it is never read here outside
`full`.

Flat layout
-----------
Pools are ragged, stored flat with contiguous per-query segments, so every
weight sweep is `np.add.reduceat` / `np.maximum.reduceat` over the whole cell at
once rather than a Python loop over queries. A 286-point simplex sweep over one
cell costs a few seconds instead of minutes.

Read-only w.r.t. every run tree. Caches under data_R1/p8_pool/.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t251_common import (ADAPTIVE_THRESHOLD, REPO, answerable_qids, layer_maps,
                         load_split, node_meta, stopword_sets)
from t255_seeds5_routing import cell, get_cache, run_of
from t261_bm25 import BM25, analyze, node_to_text

from hyem.models.adapter import build_adapter
from hyem.models.geometry import to_many_distance_fn

POOL = REPO / "data_R1" / "p8_pool"
P26 = Path(__file__).resolve().parents[2] / "reports" / "phase2_6"
CHANNELS = ["E", "B", "H", "T"]
CHANNELS_V = ["E", "B", "H", "T", "V"]
L_CH = 200                 # per-channel pool depth, same as L_e / L_h / L_B
STAGE1_K = 50              # concepts the traversal channel may look at
TOPK, ANC_K = 10, 10


# --------------------------------------------------------------------------- #
def _index(e):
    order = np.argsort(e[:, 1], kind="stable")
    e = e[order]
    childs, starts = np.unique(e[:, 1], return_index=True)
    ends = np.append(starts[1:], e.shape[0])
    return {int(c): e[a:b, 0] for c, a, b in zip(childs, starts, ends)}


def observable_parents(run: Path, proto: str, heldout_idx=None):
    """child index -> parent indices, under the graph this protocol exposes.

    `heldout_idx` mirrors the protocol onto a different split (see
    `build_pool`): the same edge filter the protocol applies to test is applied
    to those nodes instead, starting from the complete edge list.
    """
    if heldout_idx is None:
        src = run / ("edges.csv" if proto == "full" else "edges_train.csv")
        if not src.exists():
            raise FileNotFoundError(f"{src} missing for protocol {proto!r}")
        return _index(pd.read_csv(src)[["parent", "child"]].values.astype(np.int64))

    e = pd.read_csv(run / "edges.csv")[["parent", "child"]].values.astype(np.int64)
    if proto == "full":
        return _index(e)
    ho = np.zeros(int(e.max()) + 2, bool)
    ho[heldout_idx] = True
    child_ho = ho[e[:, 1]]
    drop = child_ho if proto == "edge_holdout" else (child_ho | ho[e[:, 0]])
    return _index(e[~drop])


def retrievable(run: Path, n_nodes: int, heldout_idx=None, proto=None):
    ap = run / "index_allowed_nodes.npy"
    base = np.load(ap).astype(np.int64) if ap.exists() else np.arange(n_nodes, dtype=np.int64)
    if heldout_idx is None or proto != "inductive":
        return base
    return np.setdiff1d(base, np.asarray(heldout_idx, np.int64))


def bm25_params(ds, proto, s):
    """The (k1, b) CaST-3 used on this cell, so CaST-4 differs only by channel T.

    T17.15: setting CAST_BM25_OVERRIDE to a CSV with ontology/protocol/seed/k1/b
    swaps in the values re-selected on the mirrored validation split, so the
    rebuild is a measurement rather than a second copy of this function. Unset,
    behaviour is unchanged.
    """
    ov = os.environ.get("CAST_BM25_OVERRIDE")
    if ov and Path(ov).exists():
        d = pd.read_csv(ov)
        r = d[(d.ontology == ds) & (d.protocol == proto) & (d.seed == s)]
        if len(r):
            return float(r.k1.iloc[0]), float(r.b.iloc[0])
    for tag in ("", "_eh"):
        f = P26 / f"fusion_selection{tag}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        r = d[(d.dataset == ds) & (d.protocol == proto) & (d.seed == s)]
        if len(r):
            return float(r.k1_fusion.iloc[0]), float(r.b_fusion.iloc[0])
    return 1.5, 0.75


# --------------------------------------------------------------------------- #
def build_pool(ds, proto, s, split, stage1="dense", force=False, mirror=True):
    """Flat four-channel pool for one cell/split. Cached.

    `mirror` (default on, and it matters): under `inductive` and `edge_holdout`
    the protocol removes the TEST concepts' edges, and only theirs. The
    validation concepts keep their edges and stay in the index, so the
    validation split of an inductive cell is transductive. Selecting fusion
    weights on it hands a large, silent advantage to whichever channel exploits
    transductivity -- measured here at val 0.976 against test 0.722 for the
    traversal channel on HPO, which would have driven the weight search to put
    0.80 on a channel that cannot do that at test time.

    With `mirror`, a validation pool applies the protocol's own filter to the
    VALIDATION concepts instead: the same edges are dropped and, under
    `inductive`, the same concepts leave the retrievable universe. Validation
    then poses the test-time problem, and a weight chosen on it transfers.
    Test pools are untouched. Structure embeddings still saw the validation
    edges during training; that residual is pre-existing, applies to the H
    channel under every selection rule, and is not what this fixes.
    """
    POOL.mkdir(parents=True, exist_ok=True)
    tag = "" if stage1 == "dense" else f"_{stage1}"
    # T17.15: the cache key does not encode the BM25 parameters, so a rebuild
    # under the override would silently overwrite the pools the frozen results
    # rest on. Give the override its own files instead.
    if os.environ.get("CAST_BM25_OVERRIDE"):
        tag += "_bm25ov"
    if mirror and split == "val" and proto != "full":
        tag += "_mir"
    p = POOL / f"{cell(ds, proto, s, s)}_{split}{tag}.npz"
    if p.exists() and not force:
        z = np.load(p, allow_pickle=True)
        return {k: z[k] for k in z.files if k != "meta"} | {"meta": json.loads(str(z["meta"]))}

    run = run_of(ds, proto, s, s)
    nm = node_meta(run)
    node_ids = nm["node_ids"]
    n_nodes = len(node_ids)
    id2idx = {n: i for i, n in enumerate(node_ids)}
    e_nodes = np.load(run / "emb_nodes.npy").astype(np.float32)
    u_nodes = np.load(run / "u_hyem.npy").astype(np.float32)

    acfg = json.loads((run / "train_adapter_config.json").read_text(encoding="utf-8"))
    ad = build_adapter(str(acfg.get("adapter_type", "linear")), e_nodes.shape[1],
                       u_nodes.shape[1], hidden_dim=int(acfg.get("mlp_hidden_dim", 128)),
                       dropout=float(acfg.get("mlp_dropout", 0.0)))
    ad.load_state_dict(torch.load(run / "adapter_hyem.pt", map_location="cpu"))
    ad.eval()
    dist = to_many_distance_fn(str(acfg.get("geometry", "lorentz")))

    # channels E and H come from the existing bit-identical T2.5.1 cache
    cache, side = get_cache(ds, proto, s, s, split)
    items = {q["qid"]: q for q in load_split(run, split) if q["type"] == "QH"}

    nodes = [json.loads(l) for l in open(run / "nodes.jsonl", encoding="utf-8")]
    by_id = {n["id"]: n for n in nodes}
    texts = [node_to_text(by_id[i], "label_def_1syn") for i in node_ids]

    heldout_idx = None
    if mirror and split == "val" and proto != "full":
        sp = json.loads((run / "splits.json").read_text(encoding="utf-8"))
        heldout_idx = np.array(sorted(id2idx[n] for n in sp["val"] if n in id2idx),
                               dtype=np.int64)
    par = observable_parents(run, proto, heldout_idx)
    allowed = retrievable(run, n_nodes, heldout_idx, proto)
    bm = BM25(texts, allowed=allowed)
    k1, b = bm25_params(ds, proto, s)
    allowed_mask = np.zeros(n_nodes, bool)
    allowed_mask[allowed] = True
    heldout_set = set() if heldout_idx is None else set(int(i) for i in heldout_idx)
    V = e_nodes[allowed]

    # Stage 1 in blocks: one 38k x 768 matmul per query would dominate the GO
    # cells, and only the top-STAGE1_K survives, so batch and keep just that.
    E_all = np.stack([np.asarray(items[q]["e_q"], np.float32) for q in cache.qids])
    kk = min(STAGE1_K, V.shape[0])
    TOPI = np.empty((E_all.shape[0], kk), np.int64)
    TOPS = np.empty((E_all.shape[0], kk), np.float32)
    for a in range(0, E_all.shape[0], 512):
        S = E_all[a:a + 512] @ V.T
        part = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
        r = np.arange(S.shape[0])[:, None]
        o = np.argsort(-S[r, part], axis=1, kind="stable")
        selp = part[r, o]
        TOPI[a:a + 512] = allowed[selp]
        TOPS[a:a + 512] = S[r, selp]

    qids, offs = [], [0]
    C, SE, SB, SH, ST, SV = [], [], [], [], [], []
    INE, INB, INH, INT, GOLD = [], [], [], [], []

    for i, qid in enumerate(cache.qids):
        cand, sE, sH, inE, inH = cache.slice(i)
        q = items[qid]
        e_q = np.asarray(q["e_q"], dtype=np.float32)
        focus = side[qid].get("focus")
        ex = id2idx.get(focus) if focus is not None else None

        # ---- channel B
        scB = bm.scores(analyze(side[qid].get("text", "")), k1, b)
        cb = bm.topk(scB, L_CH, exclude=ex)

        # ---- channel T: stage 1 over the allowed universe, then adjacency
        top_c, top_s = TOPI[i], TOPS[i]
        best, vote = {}, {}
        for c_, s_ in zip(top_c, top_s):
            for pv in par.get(int(c_), ()):
                pv = int(pv)
                if pv == ex or not allowed_mask[pv]:
                    continue
                if s_ > best.get(pv, -np.inf):
                    best[pv] = float(s_)
                vote[pv] = vote.get(pv, 0.0) + float(s_)
        if best:
            ct = np.fromiter(best.keys(), dtype=np.int64, count=len(best))
            st = np.fromiter(best.values(), dtype=np.float32, count=len(best))
            if ct.size > L_CH:
                keep = np.argpartition(-st, L_CH - 1)[:L_CH]
                ct, st = ct[keep], st[keep]
        else:
            ct = np.zeros(0, np.int64)

        # ---- union, then true scores for EVERY member of the pool
        pool = np.union1d(np.union1d(cand, cb), ct)
        if ex is not None:
            pool = pool[pool != ex]
        # The dense and structural indexes were built once, before the mirror,
        # so they can still return held-out concepts; mask them out so every
        # channel answers from the same universe. This shortens each channel's
        # effective top-200 by the same amount, so no channel is favoured.
        if heldout_set:
            pool = pool[~np.isin(pool, list(heldout_set))]
        if pool.size == 0:
            qids.append(qid); offs.append(offs[-1]); continue

        pos = {int(v): j for j, v in enumerate(cand)}
        have = np.array([int(v) in pos for v in pool])
        sE_full = np.empty(pool.size, np.float32)
        sH_full = np.empty(pool.size, np.float32)
        if have.any():
            src = np.array([pos[int(v)] for v in pool[have]])
            sE_full[have], sH_full[have] = sE[src], sH[src]
        miss = ~have
        if miss.any():
            with torch.no_grad():
                u_q = ad(torch.tensor(e_q)).numpy().astype(np.float32)
            sE_full[miss] = (e_nodes[pool[miss]] @ e_q).astype(np.float32)
            sH_full[miss] = (-dist(torch.tensor(u_q),
                                   torch.tensor(u_nodes[pool[miss]])).numpy()).astype(np.float32)
        sB_full = scB[pool].astype(np.float32)
        sT_full = np.zeros(pool.size, np.float32)
        sV_full = np.zeros(pool.size, np.float32)
        if best:
            hit = np.array([int(v) in best for v in pool])
            if hit.any():
                sT_full[hit] = np.array([best[int(v)] for v in pool[hit]], np.float32)
                sV_full[hit] = np.array([vote[int(v)] for v in pool[hit]], np.float32)

        gold = set(side[qid]["pos"])
        C.append(pool); SE.append(sE_full); SB.append(sB_full)
        SH.append(sH_full); ST.append(sT_full); SV.append(sV_full)
        INE.append(np.isin(pool, cand[inE])); INH.append(np.isin(pool, cand[inH]))
        INB.append(np.isin(pool, cb)); INT.append(np.isin(pool, ct))
        GOLD.append(np.array([node_ids[int(v)] in gold for v in pool]))
        qids.append(qid); offs.append(offs[-1] + pool.size)

    # per-query side information
    sws = stopword_sets(nm["id2name"], ADAPTIVE_THRESHOLD)
    qh = [q for q in load_split(run, split, with_emb=False) if q["type"] == "QH"]
    lay = layer_maps(run, qh, nm["id2name"], sws)["adaptive"]
    if heldout_idx is None:
        ans = answerable_qids(run, qh)
    else:
        # mirrored: a query is answerable when some gold parent survives the
        # filter, exactly as answerable_qids defines it against the test split
        ho_ids = {node_ids[int(i)] for i in heldout_idx}
        ans = {q["qid"] for q in qh
               if any(p not in ho_ids for p in (q.get("pos_ids") or []))}
    focus_of = {q["qid"]: q.get("focus_id") for q in qh}
    n_gold = {q["qid"]: len(q.get("pos_ids") or []) for q in qh}

    out = {
        "qids": np.array(qids, dtype=object),
        "offsets": np.asarray(offs, np.int64),
        "cand": np.concatenate(C) if C else np.zeros(0, np.int64),
        "sE": np.concatenate(SE) if C else np.zeros(0, np.float32),
        "sB": np.concatenate(SB) if C else np.zeros(0, np.float32),
        "sH": np.concatenate(SH) if C else np.zeros(0, np.float32),
        "sT": np.concatenate(ST) if C else np.zeros(0, np.float32),
        "sV": np.concatenate(SV) if C else np.zeros(0, np.float32),
        "inE": np.concatenate(INE) if C else np.zeros(0, bool),
        "inB": np.concatenate(INB) if C else np.zeros(0, bool),
        "inH": np.concatenate(INH) if C else np.zeros(0, bool),
        "inT": np.concatenate(INT) if C else np.zeros(0, bool),
        "is_gold": np.concatenate(GOLD) if C else np.zeros(0, bool),
        "layer": np.array([lay.get(q, "") for q in qids], dtype=object),
        "answerable": np.array([q in ans for q in qids]),
        "focus": np.array([focus_of.get(q, "") for q in qids], dtype=object),
        "n_gold": np.array([n_gold.get(q, 0) for q in qids], np.int64),
        "node_ids": np.array(node_ids, dtype=object),
    }
    out["meta"] = {"dataset": ds, "protocol": proto, "seed": s, "split": split,
                   "k1": k1, "b": b, "stage1": stage1, "L": L_CH,
                   "stage1_k": STAGE1_K, "n_nodes": n_nodes,
                   "n_retrievable": int(allowed.size)}
    np.savez_compressed(p, **{k: v for k, v in out.items() if k != "meta"},
                        meta=json.dumps(out["meta"]))
    print(f"[pool ] {cell(ds, proto, s, s)} {split}: {len(qids)} queries, "
          f"{out['cand'].size} candidates "
          f"({out['cand'].size / max(len(qids), 1):.0f}/query)")
    return out


# --------------------------------------------------------------------------- #
class Cell:
    """Flat pool with per-query z-scores and fast weight sweeps."""

    def __init__(self, P, mask_channels=("E", "B", "H", "T"), norm="zscore",
                 rrf_k=60.0):
        self.P = P
        self.off = P["offsets"]
        self.n_q = len(P["qids"])
        self.seg = np.repeat(np.arange(self.n_q), np.diff(self.off))
        m = np.zeros(P["cand"].size, bool)
        for ch in mask_channels:
            m |= P["inT" if ch == "V" else f"in{ch}"]
        self.mask = m
        self.norm = norm
        self.rrf_k = rrf_k
        self._restrict()

    def _restrict(self):
        """Drop non-participating candidates and rebuild contiguous segments."""
        m = self.mask
        self.cand = self.P["cand"][m]
        self.gold = self.P["is_gold"][m]
        self.seg_r = self.seg[m]
        cnt = np.bincount(self.seg_r, minlength=self.n_q)
        self.cnt = cnt
        self.off_r = np.concatenate([[0], np.cumsum(cnt)])
        self.nonempty = cnt > 0
        self.starts = self.off_r[:-1][self.nonempty]
        # Only the normalised scores are ever read again, and ten systems on a
        # GO pool would otherwise hold eight arrays of two million floats each.
        chs = CHANNELS_V if "sV" in self.P else CHANNELS
        self.z = {ch: self._norm(self.P[f"s{ch}"][m]) for ch in chs}

    def _seg_stat(self, x, fn):
        """Segment statistic broadcast back over members (empty segments skipped)."""
        v = fn(x, self.starts)
        out = np.zeros(x.size, x.dtype if x.dtype.kind == "f" else np.float64)
        out = np.repeat(v, self.cnt[self.nonempty])
        return out

    def _norm(self, x):
        x = x.astype(np.float64)
        if not self.starts.size:
            return x.astype(np.float32)
        if self.norm == "zscore":
            mean = self._seg_stat(x, lambda a, s: np.add.reduceat(a, s) / self.cnt[self.nonempty])
            sq = self._seg_stat(x * x, lambda a, s: np.add.reduceat(a, s) / self.cnt[self.nonempty])
            sd = np.sqrt(np.maximum(sq - mean * mean, 0.0))
            return ((x - mean) / (sd + 1e-6)).astype(np.float32)
        if self.norm == "minmax":
            lo = self._seg_stat(x, np.minimum.reduceat)
            hi = self._seg_stat(x, np.maximum.reduceat)
            return ((x - lo) / (hi - lo + 1e-6)).astype(np.float32)
        if self.norm in ("rank", "rrf"):
            r = np.empty(x.size)
            for a, b in zip(self.off_r[:-1], self.off_r[1:]):
                if b > a:
                    o = np.argsort(-x[a:b], kind="stable")
                    rr = np.empty(b - a)
                    rr[o] = np.arange(1, b - a + 1)
                    r[a:b] = rr
            if self.norm == "rrf":
                # Cormack et al.'s reciprocal rank fusion with the standard
                # k=60. Ranks only, so it has no score-scale parameter at all --
                # which is the point of including it: it answers "is a fitted
                # weight better than a parameter-free rank fusion?".
                return (1.0 / (self.rrf_k + r)).astype(np.float32)
            return (1.0 / r).astype(np.float32)
        raise ValueError(self.norm)

    def expand(self, v):
        """Broadcast one value per query onto that query's candidates."""
        v = np.asarray(v, np.float64)
        return np.repeat(v[self.nonempty], self.cnt[self.nonempty])

    def score(self, w: dict):
        """Fused score. A weight may be a scalar or one value per query -- the
        ablation ladder's `gate` rung and its two-level rungs need the latter."""
        s = np.zeros(self.cand.size, np.float64)
        for ch, ww in w.items():
            if np.isscalar(ww):
                if ww:
                    s += ww * self.z[ch]
            else:
                s += self.expand(ww) * self.z[ch]
        return s

    def hits_at(self, w, k=TOPK, sel=None):
        """Per-query Hits@k without materialising rankings.

        A query is a hit iff fewer than k candidates strictly outrank its best
        gold candidate; ties are resolved pessimistically (a tie does not count
        as outranking, matching argsort's stable order only when the gold comes
        first, so this is the optimistic-for-gold convention -- stated in the
        report and identical across systems, so contrasts are unaffected).
        """
        s = self.score(w)
        g = np.where(self.gold, s, -np.inf)
        gmax = np.full(self.n_q, -np.inf)
        gmax[self.nonempty] = np.maximum.reduceat(g, self.starts)
        better = (s > np.repeat(gmax[self.nonempty], self.cnt[self.nonempty])).astype(np.int64)
        nb = np.zeros(self.n_q, np.int64)
        nb[self.nonempty] = np.add.reduceat(better, self.starts)
        out = ((nb < k) & np.isfinite(gmax)).astype(np.float64)
        return out if sel is None else out[sel]

    def ranked(self, w, k=TOPK):
        """Top-k node ids per query. Only for final metric materialisation."""
        s = self.score(w)
        ids = self.P["node_ids"]
        out = []
        for a, b in zip(self.off_r[:-1], self.off_r[1:]):
            if b <= a:
                out.append([])
                continue
            o = np.argsort(-s[a:b], kind="stable")[:k]
            out.append([str(ids[int(self.cand[a + j])]) for j in o])
        return out


# --------------------------------------------------------------------------- #
def simplex(step=0.1, channels=CHANNELS):
    """All weight vectors on the simplex with the given step."""
    n = int(round(1.0 / step))
    out = []

    def rec(prefix, rem, left):
        if left == 1:
            out.append(prefix + [rem])
            return
        for i in range(rem + 1):
            rec(prefix + [i], rem - i, left - 1)

    rec([], n, len(channels))
    return [dict(zip(channels, [v * step for v in w])) for w in out]
