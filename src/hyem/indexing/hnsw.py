from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import hnswlib
import numpy as np


@dataclass
class HNSWConfig:
    space: str = "l2"  # "l2" or "cosine"
    ef_construction: int = 200
    M: int = 16
    ef_search: int = 100
    # R1 (T2.17). hnswlib's graph construction is randomised AND multithreaded,
    # so R0's indexes were not bit-reproducible: rebuilding 12 times from a
    # bit-identical model gave 12 different binaries and a Q-H Hits@10 spread of
    # ~0.001 (measured in T2.13, reports/phase2/BLOCK_A_PRIME.md section 3).
    # That noise floor is an order of magnitude below the effects we report, so
    # it never changed a conclusion -- but it has to be closed before the paper
    # can claim reproducibility. num_threads=1 is required as well: seeding
    # alone does not determine the insertion order across threads.
    random_seed: int = 100
    num_threads: int = 1


def build_hnsw_index(vectors: np.ndarray, cfg: HNSWConfig,
                     allowed: np.ndarray | None = None) -> hnswlib.Index:
    """Build an HNSW index over `vectors`.

    `allowed` (R1, task T2.2c) restricts the *target set*: only those row
    indices are inserted, but each keeps its ORIGINAL row index as its hnswlib
    label, so `node_ids[label]` stays valid everywhere downstream. This is how
    the fully inductive protocol keeps unseen (test-split) concepts out of the
    retrievable universe without renumbering anything. `allowed=None` is the
    R0 behaviour (every row indexed).
    """
    assert vectors.ndim == 2
    dim = vectors.shape[1]
    if allowed is None:
        ids = np.arange(vectors.shape[0])
        data = vectors
    else:
        ids = np.asarray(allowed, dtype=np.int64)
        data = vectors[ids]
    index = hnswlib.Index(space=cfg.space, dim=dim)
    index.init_index(max_elements=int(data.shape[0]), ef_construction=cfg.ef_construction,
                     M=cfg.M, random_seed=cfg.random_seed)
    index.add_items(data, ids, num_threads=cfg.num_threads)
    index.set_ef(cfg.ef_search)
    return index


def save_hnsw(index: hnswlib.Index, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    index.save_index(str(path))


def load_hnsw(path: str | Path, dim: int, space: str = "l2", ef_search: int = 100) -> hnswlib.Index:
    index = hnswlib.Index(space=space, dim=dim)
    index.load_index(str(path))
    index.set_ef(ef_search)
    return index


def query_hnsw(index: hnswlib.Index, vec: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    labels, distances = index.knn_query(vec.reshape(1, -1), k=k)
    return labels[0], distances[0]
