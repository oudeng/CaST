"""Geometry dispatch: the ONE thing that differs between HyEm and its twin.

Task T2.1 (R1) needs a Euclidean *twin* of the hyperbolic model, not another
baseline. R0's structural control (`euclid_kg`, `train_euclidean_graph_embeddings`)
is TransE/DistMult-flavoured: it drops the radial term, drops the radius budget
term, and its adapter drops the radius penalty too, so a hyperbolic-vs-euclid_kg
difference confounds geometry with the objective. An unaligned control is worse
than no control.

The twin therefore reuses *exactly* the same code paths (loss terms, optimizer,
schedule, init, negative sampling, adapter, index, candidate pooling, eval) and
swaps only the distance function:

    lorentz    d(u,v) = arcosh( cosh r_u cosh r_v - sinh r_u sinh r_v cos t )
    euclidean  d(u,v) = || u - v ||_2

Both act on the same object -- the R^d coordinate stored in `u_hyem.npy`. Under
`lorentz` that coordinate is a tangent vector at the origin (normal
coordinates); under `euclidean` it is just a point of R^d. Every other consumer
of the array (norm-based radial term, norm-based radius budget, l2 HNSW index)
is literally the same code.

Importing this module constructs nothing and consumes no RNG, so a
`geometry="lorentz"` run is bit-for-bit identical to the pre-T2.1 code (see
`train_graph.py` for why RNG order matters).
"""
from __future__ import annotations

from typing import Callable

import torch

from .hyperbolic import (
    lorentz_distance,
    lorentz_distance_pairwise,
    lorentz_distance_to_many,
)

GEOMETRIES = ("lorentz", "euclidean")


def _check(geometry: str) -> str:
    g = (geometry or "lorentz").lower()
    if g not in GEOMETRIES:
        raise ValueError(f"Unknown geometry={geometry!r}; expected one of {GEOMETRIES}")
    return g


def euclidean_distance(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Elementwise ||u - v||_2 over the last axis. Twin of `lorentz_distance`."""
    return torch.linalg.norm(u - v, dim=-1)


def euclidean_distance_to_many(u: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """||u - V_i||_2 for one u (d,) against many V (n,d). Twin of `lorentz_distance_to_many`."""
    if u.ndim != 1:
        raise ValueError(f"Expected u to have shape (d,), got {tuple(u.shape)}")
    if V.ndim != 2:
        raise ValueError(f"Expected V to have shape (n,d), got {tuple(V.shape)}")
    return torch.linalg.norm(V - u[None, :], dim=-1)


def euclidean_distance_pairwise(U: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """All-pairs ||U_i - V_j||_2 -> (m,n). Twin of `lorentz_distance_pairwise`."""
    if U.ndim != 2 or V.ndim != 2:
        raise ValueError(f"Expected 2-D inputs, got {tuple(U.shape)} and {tuple(V.shape)}")
    return torch.cdist(U, V, p=2)


def pair_distance_fn(geometry: str) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    return lorentz_distance if _check(geometry) == "lorentz" else euclidean_distance


def to_many_distance_fn(geometry: str) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    return lorentz_distance_to_many if _check(geometry) == "lorentz" else euclidean_distance_to_many


def pairwise_distance_fn(geometry: str) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    return lorentz_distance_pairwise if _check(geometry) == "lorentz" else euclidean_distance_pairwise
