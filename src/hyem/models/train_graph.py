from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .geometry import pair_distance_fn, pairwise_distance_fn


class EdgeDataset(Dataset):
    def __init__(self, edges: np.ndarray):
        assert edges.ndim == 2 and edges.shape[1] == 2
        self.edges = edges.astype(np.int64)

    def __len__(self) -> int:
        return self.edges.shape[0]

    def __getitem__(self, idx: int) -> Tuple[int, int]:
        p, c = self.edges[idx]
        return int(p), int(c)


@dataclass
class GraphTrainConfig:
    dim: int = 32
    lr: float = 1e-2
    epochs: int = 10
    batch_size: int = 1024
    neg_k: int = 10
    margin: float = 1.0
    radial_margin: float = 0.1
    weight_radial: float = 0.1
    radius_budget: float = 3.0
    weight_radius: float = 0.1
    # --- R1 addition (decision D5): the L_text term ---------------------------
    # The paper's objective (HyEm_main_R0.tex:318) is
    #     L = L_hier + lambda_text * L_text + lambda_R * L_R
    # but R0's code implemented only L_hier (loss_rank + weight_radial*loss_radial)
    # and L_R (loss_R); no text embedding was ever read in this stage. The text
    # signal entered only later, in the adapter, where the node coordinates are
    # already FROZEN (adapter.py: "node_u fixed"), so L_text never influenced
    # {x_v} at all. weight_text is lambda_text; 0.0 reproduces R0 exactly.
    weight_text: float = 0.0
    text_temperature: float = 1.0
    # --- R1 addition (task T2.1): the Euclidean twin -------------------------
    # "lorentz" is the R0/HyEm model. "euclidean" swaps ONLY the distance
    # function (see models/geometry.py); every loss term, hyperparameter, init
    # and RNG draw below is shared code. Default "lorentz" reproduces R0
    # bit-for-bit.
    geometry: str = "lorentz"
    device: str = "cpu"


def _sample_negatives(num_nodes: int, batch_size: int, neg_k: int, device: str) -> torch.Tensor:
    # Uniform negative sampling. Shape: (batch, neg_k)
    return torch.randint(0, num_nodes, size=(batch_size, neg_k), device=device)


def train_hyperbolic_graph_embeddings(
    num_nodes: int,
    edges: np.ndarray,
    cfg: GraphTrainConfig,
    text_emb: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Train hyperbolic (Lorentz) embeddings using a lightweight ranking loss.

    `text_emb` (N, d_text) are the FROZEN S-BioBERT node embeddings. They are
    used only when cfg.weight_text > 0, to add the paper's L_text term (see
    GraphTrainConfig.weight_text). When cfg.weight_text == 0 no text tensor and
    no projection module are created, so the RNG stream and hence the resulting
    embeddings are bit-for-bit identical to R0.

    `cfg.geometry` selects the distance function and NOTHING else (task T2.1):
    "lorentz" is HyEm, "euclidean" is its twin. The ranking term, the radial
    term, the radius-budget term, the optimizer, lr, epochs, batch size, neg_k,
    margin, the N(0, 0.01) init and the DataLoader shuffle order are the same
    lines of code in both cases -- the dispatch below binds a function, it
    builds no module and draws no random number.
    """
    dist = pair_distance_fn(cfg.geometry)
    dist_pairwise = pairwise_distance_fn(cfg.geometry)

    ds = EdgeDataset(edges)
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True)

    emb = nn.Embedding(num_nodes, cfg.dim)
    # small init helps avoid huge radii early
    nn.init.normal_(emb.weight, mean=0.0, std=0.01)

    emb.to(cfg.device)

    # L_text plumbing. Built *after* emb so that the weight_text == 0 path does
    # not touch the RNG at all (nn.Linear init would otherwise shift the CPU
    # generator and change the DataLoader shuffle order).
    use_text = cfg.weight_text > 0 and text_emb is not None
    text_proj: Optional[nn.Module] = None
    text_emb_t: Optional[torch.Tensor] = None
    if use_text:
        text_emb_t = torch.tensor(np.asarray(text_emb, dtype=np.float32), device=cfg.device)
        # A single trainable linear map e_v -> tangent space at the origin. The
        # node text embedding itself stays frozen; only this projection and the
        # node coordinates {x_v} are learned.
        text_proj = nn.Linear(text_emb_t.shape[1], cfg.dim).to(cfg.device)
        params = list(emb.parameters()) + list(text_proj.parameters())
    else:
        params = list(emb.parameters())

    opt = torch.optim.Adam(params, lr=cfg.lr)

    for ep in range(cfg.epochs):
        emb.train()
        losses = []
        for p_idx, c_idx in dl:
            p_idx = p_idx.to(cfg.device)
            c_idx = c_idx.to(cfg.device)

            u_p = emb(p_idx)  # (b,d)
            u_c = emb(c_idx)  # (b,d)

            # positive distances
            d_pos = dist(u_p, u_c)  # (b,)

            # negatives: sample nodes for each parent
            neg_idx = _sample_negatives(num_nodes, u_p.shape[0], cfg.neg_k, cfg.device)  # (b,k)
            u_n = emb(neg_idx)  # (b,k,d)

            # expand u_p to match
            u_p_exp = u_p[:, None, :].expand_as(u_n)  # (b,k,d)
            d_neg = dist(u_p_exp.reshape(-1, cfg.dim), u_n.reshape(-1, cfg.dim)).reshape(-1, cfg.neg_k)  # (b,k)

            # ranking loss: want d_pos + margin <= d_neg
            loss_rank = torch.relu(cfg.margin + d_pos[:, None] - d_neg).mean()

            # radial order: r_c >= r_p + radial_margin
            r_p = torch.linalg.norm(u_p, dim=-1)
            r_c = torch.linalg.norm(u_c, dim=-1)
            loss_radial = torch.relu(cfg.radial_margin + r_p - r_c).mean()

            # radius budget penalty
            if cfg.weight_radius > 0:
                r_all = torch.linalg.norm(torch.cat([u_p, u_c], dim=0), dim=-1)
                loss_R = torch.relu(r_all - cfg.radius_budget).pow(2).mean()
            else:
                loss_R = torch.tensor(0.0, device=cfg.device)

            # --- L_text (R1, decision D5) --------------------------------------
            # InfoNCE (not plain cosine) between the projected frozen text vector
            # t_v = W e_v and the learned node coordinate x_v, scored by the same
            # hyperbolic distance used everywhere else.
            #
            # Why InfoNCE: (i) it is the objective the adapter stage already uses
            # (adapter.py: cross-entropy over -lorentz_distance logits), so the
            # text signal that shapes {x_v} is the same signal the retriever will
            # later score with; (ii) a pure cosine/attraction term has no
            # repulsive counterpart -- it would drag all x_v toward a common
            # text-defined direction and fight loss_radial, whereas InfoNCE
            # constrains only *relative* geometry.
            #
            # Negatives are the other nodes in the same edge batch. Those exact
            # nodes are the ones loss_R above penalises, so every node whose
            # coordinate L_text pushes on is also inside the radius budget term.
            if text_proj is not None:
                node_b = torch.cat([p_idx, c_idx], dim=0)          # (2b,)
                x_b = torch.cat([u_p, u_c], dim=0)                 # (2b,d), trainable
                t_b = text_proj(text_emb_t[node_b])                # (2b,d)
                logits_t = -dist_pairwise(t_b, x_b) / cfg.text_temperature
                # A node can appear twice in a batch (parent of one edge, child of
                # another); mask those off-diagonal duplicates so they are not
                # counted as negatives against themselves.
                same = node_b[:, None] == node_b[None, :]
                eye = torch.eye(node_b.shape[0], dtype=torch.bool, device=cfg.device)
                logits_t = logits_t.masked_fill(same & ~eye, float("-inf"))
                labels_t = torch.arange(node_b.shape[0], device=cfg.device)
                loss_text = nn.functional.cross_entropy(logits_t, labels_t)
            else:
                loss_text = torch.tensor(0.0, device=cfg.device)

            loss = (
                loss_rank
                + cfg.weight_radial * loss_radial
                + cfg.weight_text * loss_text
                + cfg.weight_radius * loss_R
            )

            opt.zero_grad()
            loss.backward()
            opt.step()

            losses.append(float(loss.detach().cpu().item()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        print(f"[{cfg.geometry}-graph] epoch {ep+1}/{cfg.epochs} loss={mean_loss:.4f}")

    return emb.weight.detach().cpu().numpy().astype(np.float32)


def train_euclidean_graph_embeddings(
    num_nodes: int,
    edges: np.ndarray,
    cfg: GraphTrainConfig,
) -> np.ndarray:
    """Train Euclidean graph embeddings with the same ranking loss for a baseline."""
    ds = EdgeDataset(edges)
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True)

    emb = nn.Embedding(num_nodes, cfg.dim)
    nn.init.normal_(emb.weight, mean=0.0, std=0.01)

    emb.to(cfg.device)
    opt = torch.optim.Adam(emb.parameters(), lr=cfg.lr)

    for ep in range(cfg.epochs):
        emb.train()
        losses = []
        for p_idx, c_idx in dl:
            p_idx = p_idx.to(cfg.device)
            c_idx = c_idx.to(cfg.device)
            z_p = emb(p_idx)
            z_c = emb(c_idx)
            d_pos = torch.linalg.norm(z_p - z_c, dim=-1)  # (b,)

            neg_idx = _sample_negatives(num_nodes, z_p.shape[0], cfg.neg_k, cfg.device)
            z_n = emb(neg_idx)  # (b,k,d)
            z_p_exp = z_p[:, None, :].expand_as(z_n)
            d_neg = torch.linalg.norm(z_p_exp - z_n, dim=-1)  # (b,k)

            loss_rank = torch.relu(cfg.margin + d_pos[:, None] - d_neg).mean()
            loss = loss_rank

            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu().item()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        print(f"[euclidean-graph] epoch {ep+1}/{cfg.epochs} loss={mean_loss:.4f}")

    return emb.weight.detach().cpu().numpy().astype(np.float32)
