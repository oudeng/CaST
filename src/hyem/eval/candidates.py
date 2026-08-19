"""Cache pooled candidates and their two similarity scores, once per run.

The α sweep (T1.5b), the four score-alignment schemes, the controlled gate-flip
experiment (T1.5c) and the 3x3 candidate-source x rerank-geometry ablation
(T1.6) all re-rank the *same* candidate pool under different scoring rules.
Re-running HNSW for each combination would repeat identical ANN work thousands
of times, so the ANN pass and the two score vectors are computed once here and
everything downstream is numpy on the cached arrays.

Cached per query: the union pool C = C_E ∪ C_H, membership masks for C_E and
C_H separately (needed to isolate the candidate-generation contribution), and

    s_E = cos(e_q, e_v)          Euclidean text similarity
    s_H = -d_Lorentz(u_q, u_v)   hyperbolic similarity

Ragged pools are stored flat with offsets rather than padded.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..indexing.hnsw import query_hnsw
from ..models.geometry import to_many_distance_fn

CANDIDATE_SOURCES = ["C_H", "C_E", "C_H|C_E"]
RERANK_GEOMETRIES = ["euclidean", "hyperbolic", "mixed"]
NORM_SCHEMES = ["zscore", "temp", "minmax", "rrf"]


@dataclass
class CandidateCache:
    """Flat storage for ragged per-query candidate pools."""
    qids: List[str]
    qtypes: List[str]
    offsets: np.ndarray      # (n_q + 1,) int64
    cand: np.ndarray         # (total,) int64  node indices
    s_E: np.ndarray          # (total,) float32
    s_H: np.ndarray          # (total,) float32
    in_CE: np.ndarray        # (total,) bool
    in_CH: np.ndarray        # (total,) bool
    node_ids: List[str]
    meta: Dict[str, object]

    def __len__(self) -> int:
        return len(self.qids)

    def slice(self, i: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        return self.cand[a:b], self.s_E[a:b], self.s_H[a:b], self.in_CE[a:b], self.in_CH[a:b]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            qids=np.array(self.qids, dtype=object),
            qtypes=np.array(self.qtypes, dtype=object),
            offsets=self.offsets, cand=self.cand,
            s_E=self.s_E, s_H=self.s_H,
            in_CE=self.in_CE, in_CH=self.in_CH,
            node_ids=np.array(self.node_ids, dtype=object),
            meta=json.dumps(self.meta),
        )

    @staticmethod
    def load(path: Path) -> "CandidateCache":
        z = np.load(Path(path), allow_pickle=True)
        return CandidateCache(
            qids=list(z["qids"]), qtypes=list(z["qtypes"]),
            offsets=z["offsets"], cand=z["cand"],
            s_E=z["s_E"], s_H=z["s_H"],
            in_CE=z["in_CE"], in_CH=z["in_CH"],
            node_ids=list(z["node_ids"]),
            meta=json.loads(str(z["meta"])),
        )


def build_cache(
    queries: Sequence[dict],
    node_ids: Sequence[str],
    e_nodes: np.ndarray,
    u_nodes: np.ndarray,
    idx_E,
    idx_H,
    adapter_hyp,
    L_e: int = 200,
    L_h: int = 200,
    meta: Optional[Dict[str, object]] = None,
    geometry: str = "lorentz",
) -> CandidateCache:
    """Run the ANN pass once and cache pooled candidates with both score vectors.

    `geometry` (R1 task T2.1) selects s_H's distance: "lorentz" for HyEm,
    "euclidean" for the twin. Everything else -- pools, masks, s_E -- is shared.
    """
    _dist_to_many = to_many_distance_fn(geometry)
    device = next(adapter_hyp.parameters()).device

    qids, qtypes = [], []
    offs = [0]
    all_cand, all_sE, all_sH, all_inE, all_inH = [], [], [], [], []

    for q in queries:
        e_q = np.asarray(q["e_q"], dtype=np.float32)
        with torch.no_grad():
            u_q = (
                adapter_hyp(torch.tensor(e_q, dtype=torch.float32, device=device))
                .detach().cpu().numpy().astype(np.float32)
            )

        lab_E, _ = query_hnsw(idx_E, e_q, k=L_e)
        lab_H, _ = query_hnsw(idx_H, u_q, k=L_h)
        set_E = {int(i) for i in lab_E}
        set_H = {int(i) for i in lab_H}

        # The focus node is excluded at retrieval time in R0 (a Q-H query must
        # not answer itself); keep that behaviour so cached ranks match.
        focus = q.get("focus_id")
        pool = sorted(set_E | set_H)
        if focus is not None:
            pool = [i for i in pool if node_ids[i] != focus]
        if not pool:
            qids.append(q["qid"]); qtypes.append(q["type"]); offs.append(offs[-1])
            continue

        idx = np.asarray(pool, dtype=np.int64)
        s_E = e_nodes[idx] @ e_q                       # embeddings are L2-normalized
        u_c = torch.tensor(u_nodes[idx], dtype=torch.float32)
        d = _dist_to_many(
            torch.tensor(u_q, dtype=torch.float32), u_c
        ).detach().cpu().numpy()
        s_H = -d

        all_cand.append(idx)
        all_sE.append(s_E.astype(np.float32))
        all_sH.append(s_H.astype(np.float32))
        all_inE.append(np.array([i in set_E for i in pool], dtype=bool))
        all_inH.append(np.array([i in set_H for i in pool], dtype=bool))
        qids.append(q["qid"]); qtypes.append(q["type"])
        offs.append(offs[-1] + idx.size)

    return CandidateCache(
        qids=qids, qtypes=qtypes,
        offsets=np.asarray(offs, dtype=np.int64),
        cand=np.concatenate(all_cand) if all_cand else np.zeros(0, np.int64),
        s_E=np.concatenate(all_sE) if all_sE else np.zeros(0, np.float32),
        s_H=np.concatenate(all_sH) if all_sH else np.zeros(0, np.float32),
        in_CE=np.concatenate(all_inE) if all_inE else np.zeros(0, bool),
        in_CH=np.concatenate(all_inH) if all_inH else np.zeros(0, bool),
        node_ids=list(node_ids),
        meta={**(meta or {}), "L_e": L_e, "L_h": L_h},
    )


# --------------------------------------------------------------------------
# score normalization
# --------------------------------------------------------------------------

def _zscore(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return (x - x.mean()) / (x.std() + eps)


def _minmax(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo + eps)


def _ranks(x: np.ndarray) -> np.ndarray:
    """1-based ranks, best (largest) score = rank 1."""
    order = np.argsort(-x, kind="stable")
    r = np.empty_like(order)
    r[order] = np.arange(1, x.size + 1)
    return r


def combine(
    s_E: np.ndarray,
    s_H: np.ndarray,
    alpha: float,
    scheme: str = "zscore",
    tau_E: float = 1.0,
    tau_H: float = 1.0,
    rrf_k: float = 60.0,
) -> np.ndarray:
    """Fuse the two score vectors into one, higher is better.

    zscore  per-query standardization. R0's shipped behaviour; note the
            effective weighting depends on each pool's empirical std, so it is
            *not* equivalent to a fixed temperature.
    temp    fixed temperatures s/tau, tuned once on val and then frozen.
    minmax  per-query rescaling to [0, 1].
    rrf     reciprocal rank fusion, alpha/(k+rank_H) + (1-alpha)/(k+rank_E).
            Uses only ranks, so it has no score-scale parameter at all -- the
            cleanest answer to "soft mixing depends on manually tuned
            temperatures" (Reviewer 1 comment 12).
    """
    if scheme == "zscore":
        return alpha * _zscore(s_H) + (1.0 - alpha) * _zscore(s_E)
    if scheme == "temp":
        return alpha * (s_H / tau_H) + (1.0 - alpha) * (s_E / tau_E)
    if scheme == "minmax":
        return alpha * _minmax(s_H) + (1.0 - alpha) * _minmax(s_E)
    if scheme == "rrf":
        rH, rE = _ranks(s_H), _ranks(s_E)
        return alpha / (rrf_k + rH) + (1.0 - alpha) / (rrf_k + rE)
    raise ValueError(f"unknown scheme {scheme!r}; expected one of {NORM_SCHEMES}")


def rerank(
    cache: CandidateCache,
    alpha,
    scheme: str = "zscore",
    candidate_source: str = "C_H|C_E",
    k: int = 10,
    tau_E: float = 1.0,
    tau_H: float = 1.0,
    rrf_k: float = 60.0,
) -> List[List[str]]:
    """Re-rank every cached query. `alpha` is a scalar or a per-query sequence.

    candidate_source restricts the pool before scoring, which is what separates
    "the candidates were never retrieved" from "the reranker ordered them badly".
    """
    per_query_alpha = not np.isscalar(alpha)
    if per_query_alpha:
        alpha = np.asarray(alpha, dtype=np.float64)
        if alpha.size != len(cache):
            raise ValueError(f"alpha has {alpha.size} entries, cache has {len(cache)} queries")

    out: List[List[str]] = []
    for i in range(len(cache)):
        cand, s_E, s_H, in_E, in_H = cache.slice(i)
        if cand.size == 0:
            out.append([])
            continue

        if candidate_source == "C_E":
            mask = in_E
        elif candidate_source == "C_H":
            mask = in_H
        elif candidate_source == "C_H|C_E":
            mask = np.ones(cand.size, dtype=bool)
        else:
            raise ValueError(f"unknown candidate_source {candidate_source!r}")

        if not mask.any():
            out.append([])
            continue

        c, sE, sH = cand[mask], s_E[mask], s_H[mask]
        a = float(alpha[i]) if per_query_alpha else float(alpha)
        score = combine(sE, sH, a, scheme, tau_E=tau_E, tau_H=tau_H, rrf_k=rrf_k)
        order = np.argsort(-score, kind="stable")[:k]
        out.append([cache.node_ids[int(c[j])] for j in order])
    return out


def pool_recall(
    cache: CandidateCache,
    gold: Dict[str, set],
    candidate_source: str = "C_H|C_E",
) -> Dict[str, float]:
    """Fraction of queries whose candidate pool contains at least one gold item.

    This is the ceiling any reranker can reach on that pool. Reporting it
    alongside the 3x3 ablation separates a retrieval failure from a ranking one.
    """
    hits, total = 0, 0
    for i, qid in enumerate(cache.qids):
        g = gold.get(qid)
        if not g:
            continue
        cand, _, _, in_E, in_H = cache.slice(i)
        if candidate_source == "C_E":
            cand = cand[in_E]
        elif candidate_source == "C_H":
            cand = cand[in_H]
        ids = {cache.node_ids[int(j)] for j in cand}
        total += 1
        hits += bool(ids & g)
    return {"recall": hits / total if total else float("nan"), "n": total}
