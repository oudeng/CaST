"""Random-walk structural embeddings: DeepWalk / node2vec(p=q=1) + SGNS.

Task T2.19 (R1). Reviewer 1 comment 13 asks for a comparison against a static
ontology embedding such as OWL2Vec*. Decision D10 replaces OWL2Vec* with a
random-walk family, so that the paper carries THREE structural-embedding
families with three different objectives:

  1. margin-ranking twin  (`train_hyperbolic_graph_embeddings`, both geometries)
     -- pairwise max-margin ranking of a positive is-a edge against uniform
     negatives, plus a radial term and a radius budget.
  2. TransE-style `euclid_kg` (`train_euclidean_graph_embeddings`)
     -- the same margin ranking with the radial/budget terms removed.
  3. random walk (THIS MODULE)
     -- no edge-level loss at all. Truncated random walks turn the graph into a
     corpus of node sequences and a skip-gram-with-negative-sampling word2vec
     objective fits co-occurrence statistics of that corpus. The supervision
     signal is a *window* over a walk, not an edge.

If all three land on the same capacity curve in d, "capacity, not geometry and
not the objective" becomes very hard to dispute. That is the whole point, so
NOTHING HERE IS TUNED: every value is the published default of DeepWalk /
node2vec / word2vec, and they are all recorded in RandomWalkConfig so the
report can list them.

gensim is not installed in this environment and the task forbids installing it,
so the skip-gram is reimplemented below (~140 lines). It is a faithful
vectorised port of word2vec's `sg + negative` path:
  * reduced ("dynamic") window: for a centre at position i, b ~ U{1..window}
    and only contexts within +/- b are used;
  * negative sampling from the unigram distribution raised to `ns_exponent`;
  * input (`W_in`) and output (`W_out`) tables, W_in ~ U(-0.5/d, 0.5/d),
    W_out = 0, exactly as in the C implementation;
  * plain SGD with a linearly decaying learning rate 0.025 -> 0.0001 and a
    SUM-reduced loss, so a minibatch approximates B sequential per-pair updates
    (a given node recurs ~1.6 times per 8192-pair batch on a 5k-node graph, so
    the approximation is tight);
  * the final embedding is W_in, the word2vec convention.

WHY THE WALKS ARE UNDIRECTED. `edges.csv` stores directed is-a edges
(parent, child). A walk that may only descend dies at the first leaf -- and
leaves are the majority of an ontology subset -- while a walk that may only
ascend dies at the root after a handful of steps; either way most nodes never
acquire a context. DeepWalk and node2vec are both defined on undirected graphs,
and RDF2Vec/OWL2Vec* obtain the same effect by materialising inverse
properties. Making the is-a edge traversable in both directions is therefore
the standard construction, and it is also the one that produces the contexts
the Q-H task needs: a window over an undirected walk contains parent-child
pairs AND sibling pairs. The direction of the edge is thereby discarded, which
is a genuine property of this family and is reported as such.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class RandomWalkConfig:
    """Every knob of the random-walk family. All values are published defaults."""

    dim: int = 32
    # --- walk generation (DeepWalk / node2vec defaults) ---------------------
    num_walks: int = 10           # node2vec: r = 10 walks per node
    walk_length: int = 80         # node2vec: l = 80
    p: float = 1.0                # node2vec return parameter; 1.0 => 1st-order
    q: float = 1.0                # node2vec in-out parameter; 1.0 => DeepWalk
    undirected: bool = True       # see the module docstring
    # --- skip-gram with negative sampling (word2vec defaults) --------------
    window: int = 10              # node2vec: k = 10, reduced-window sampling
    negative: int = 5             # word2vec default
    epochs: int = 5               # gensim Word2Vec default
    lr: float = 0.025             # word2vec `alpha`
    min_lr: float = 1e-4          # word2vec `min_alpha`
    ns_exponent: float = 0.75     # word2vec unigram^0.75
    subsample: float = 1e-3       # gensim `sample` default, see note
    max_exp: float = 6.0          # word2vec MAX_EXP: skip updates outside +/-6
    min_count: int = 0            # vocabulary = every node, incl. isolated ones
    # --- vectorisation details (not hyperparameters of the method) ----------
    batch_size: int = 8192
    walk_chunk: int = 5000
    # --- post-processing ----------------------------------------------------
    normalize: bool = True        # L2-normalise the node vectors, see note
    device: str = "cpu"
    seed: int = 0


# NOTE on `subsample` and `max_exp` -- BOTH ARE word2vec DEFAULTS, and both are
# here because the first attempt left them out and DO-5k diverged.
#
# DO-5k has a degree-771 hub that takes 4.9% of all walk tokens (HPO-5k's
# busiest node takes 0.8%). The vectorised trainer below applies a SUM-reduced
# loss over a minibatch, which mimics word2vec's per-pair SGD only while a given
# node recurs rarely inside a batch; the DO hub recurs ~800 times per 8192-pair
# batch, all updates are computed at the same pre-update point, and the
# resulting overshoot sent every DO cell to NaN. The two features the reference
# implementation actually has are exactly what bounds this:
#   subsample  gensim's `sample`, default 1e-3: a token of corpus frequency f
#              is kept with probability (sqrt(f/t)+1)*(t/f). The DO hub is kept
#              ~16% of the time, which is the very purpose of the option.
#   max_exp    word2vec's MAX_EXP = 6: the C code SKIPS an update whose dot
#              product falls outside [-6, 6] (`if (f > MAX_EXP) continue;`),
#              which caps how far a saturated pair can push a vector.
# Neither was tuned: both are the published defaults, and switching them on was
# a move TOWARDS the reference implementation, not away from it. The one
# approximation that remains is that subsampled-out tokens are masked in place
# rather than deleted, so a window does not close up over them as it does in
# word2vec; that shortens the effective window slightly and is recorded here.
#
# NOTE on `normalize`. Skip-gram vectors are conventionally compared by cosine
# (gensim's `most_similar` normalises before scoring). Every downstream stage of
# this pipeline -- the InfoNCE adapter, the HNSW `l2` index, the reranker --
# scores with ||u_q - u_v||_2. On the unit sphere ||a-b||^2 = 2 - 2 cos(a,b), so
# L2 ranking IS cosine ranking: normalising lets the random-walk family keep its
# conventional metric while running through byte-identical downstream code. It
# also keeps every node norm at 1.0, i.e. inside the adapter's radius budget
# R = 3.0, exactly as the twin's radius-budget term keeps its own nodes inside.
# `normalize=False` is kept available and is reported as a robustness check.


def build_adjacency(num_nodes: int, edges: np.ndarray, undirected: bool = True
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """CSR adjacency (indptr, neighbours) over `edges` of shape (E, 2)."""
    e = np.asarray(edges, dtype=np.int64)
    if e.ndim != 2 or e.shape[1] != 2:
        raise ValueError(f"edges must be (E,2), got {e.shape}")
    if undirected:
        src = np.concatenate([e[:, 0], e[:, 1]])
        dst = np.concatenate([e[:, 1], e[:, 0]])
    else:
        src, dst = e[:, 0], e[:, 1]
    order = np.argsort(src, kind="stable")
    src, dst = src[order], dst[order]
    counts = np.bincount(src, minlength=num_nodes)
    indptr = np.zeros(num_nodes + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    return indptr, dst.astype(np.int64)


def random_walks(indptr: np.ndarray, nbrs: np.ndarray, num_nodes: int,
                 num_walks: int, walk_length: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform first-order truncated random walks (node2vec with p = q = 1).

    Returns an (num_nodes*num_walks, walk_length) int64 matrix, -1 padded. A
    walk that reaches a node of degree 0 stops there -- under the `inductive`
    protocol every test node has had all its edges removed, so it is isolated
    and simply never enters any context window. That is the correct inductive
    behaviour and it mirrors what the twin does (an isolated node receives no
    positive edge either).
    """
    deg = np.diff(indptr)
    starts = np.repeat(np.arange(num_nodes, dtype=np.int64), num_walks)
    rng.shuffle(starts)  # DeepWalk shuffles the node order of every pass
    W = np.full((starts.size, walk_length), -1, dtype=np.int64)
    cur = starts.copy()
    W[:, 0] = cur
    alive = deg[cur] > 0
    for t in range(1, walk_length):
        idx = np.flatnonzero(alive)
        if idx.size == 0:
            break
        c = cur[idx]
        pick = indptr[c] + (rng.random(idx.size) * deg[c]).astype(np.int64)
        nxt = nbrs[pick]
        W[idx, t] = nxt
        cur[idx] = nxt
        alive[idx] = deg[nxt] > 0
    return W


def _skipgram_pairs(Wc: torch.Tensor, window: int, gen: torch.Generator
                    ) -> Tuple[torch.Tensor, torch.Tensor]:
    """word2vec reduced-window skip-gram pairs for a chunk of walks.

    `Wc` is (m, L), -1 padded. For every position a window half-width
    b ~ U{1..window} is drawn; a pair (centre, context) survives iff the offset
    is <= the CENTRE's b. Both directions are emitted, which is what the C
    implementation does as it sweeps the centre across the sentence.
    """
    m, L = Wc.shape
    dev = Wc.device
    b = torch.randint(1, window + 1, (m, L), device=dev, generator=gen)
    centres, contexts = [], []
    for o in range(1, min(window, L - 1) + 1):
        a, c = Wc[:, : L - o], Wc[:, o:]
        valid = (a >= 0) & (c >= 0)
        m1 = valid & (b[:, : L - o] >= o)          # centre = a, context = c
        centres.append(a[m1]); contexts.append(c[m1])
        m2 = valid & (b[:, o:] >= o)               # centre = c, context = a
        centres.append(c[m2]); contexts.append(a[m2])
    return torch.cat(centres), torch.cat(contexts)


def train_randomwalk_embeddings(
    num_nodes: int,
    edges: np.ndarray,
    cfg: RandomWalkConfig,
    verbose: bool = True,
) -> np.ndarray:
    """DeepWalk/node2vec(p=q=1) walks + SGNS. Returns (num_nodes, cfg.dim) float32."""
    if cfg.p != 1.0 or cfg.q != 1.0:
        raise NotImplementedError("only the first-order walk (p = q = 1) is implemented")
    dev = torch.device(cfg.device)
    rng = np.random.default_rng(cfg.seed)
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(cfg.seed))

    indptr, nbrs = build_adjacency(num_nodes, edges, undirected=cfg.undirected)
    deg = np.diff(indptr)
    W = random_walks(indptr, nbrs, num_nodes, cfg.num_walks, cfg.walk_length, rng)
    n_tokens = int((W >= 0).sum())
    if verbose:
        print(f"[rwalk] {num_nodes} nodes ({int((deg == 0).sum())} isolated), "
              f"{np.asarray(edges).shape[0]} edges -> {W.shape[0]} walks, "
              f"{n_tokens} tokens (mean length {n_tokens / W.shape[0]:.1f})")

    # --- vocabulary / negative-sampling distribution (unigram ^ ns_exponent) --
    counts = np.bincount(W[W >= 0].ravel(), minlength=num_nodes).astype(np.float64)
    w = counts ** cfg.ns_exponent
    if w.sum() <= 0:
        raise ValueError("empty walk corpus")
    cdf = torch.tensor(np.cumsum(w / w.sum()), dtype=torch.float32, device=dev)
    cdf[-1] = 1.0

    # --- word2vec frequent-token subsampling (`sample`) ----------------------
    # keep prob = (sqrt(f/t) + 1) * (t/f), clipped at 1; drawn afresh for every
    # chunk, as word2vec redraws it for every pass over a sentence.
    if cfg.subsample > 0:
        f = counts / max(1.0, counts.sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            keep = np.where(f > 0, (np.sqrt(f / cfg.subsample) + 1.0) * (cfg.subsample / f), 1.0)
        keep = np.clip(np.nan_to_num(keep, nan=1.0, posinf=1.0), 0.0, 1.0)
        keep_t = torch.tensor(keep, dtype=torch.float32, device=dev)
        if verbose:
            n_ds = int((keep < 1.0).sum())
            print(f"[rwalk-sgns] subsample t={cfg.subsample}: {n_ds} node types down-sampled, "
                  f"min keep prob {keep[counts > 0].min():.3f}")
    else:
        keep_t = None

    # --- word2vec initialisation --------------------------------------------
    W_in = torch.empty(num_nodes, cfg.dim, device=dev)
    W_in.uniform_(-0.5 / cfg.dim, 0.5 / cfg.dim, generator=gen)
    W_out = torch.zeros(num_nodes, cfg.dim, device=dev)
    W_in.requires_grad_(True)
    W_out.requires_grad_(True)
    opt = torch.optim.SGD([W_in, W_out], lr=cfg.lr)

    Wt = torch.tensor(W, dtype=torch.long, device=dev)
    n_chunks = int(np.ceil(Wt.shape[0] / cfg.walk_chunk))
    # Total-step count is only known after the first chunk, so approximate the
    # linear lr decay by *progress through the corpus*, which is exactly what
    # word2vec does (it decays on words-processed, not on steps).
    total_tokens = float(n_tokens * cfg.epochs)
    seen_tokens = 0.0

    for ep in range(cfg.epochs):
        losses, npairs = [], 0
        for ci in range(n_chunks):
            Wc = Wt[ci * cfg.walk_chunk:(ci + 1) * cfg.walk_chunk]
            # word2vec decays the lr on RAW tokens read, before the subsampling
            # skip, so count them here.
            seen_tokens += float((Wc >= 0).sum())
            if keep_t is not None:
                drop = torch.rand(Wc.shape, device=dev, generator=gen) >= keep_t[Wc.clamp_min(0)]
                Wc = Wc.masked_fill(drop, -1)
            ctr, ctx = _skipgram_pairs(Wc, cfg.window, gen)
            perm = torch.randperm(ctr.numel(), device=dev, generator=gen)
            ctr, ctx = ctr[perm], ctx[perm]
            npairs += ctr.numel()
            lr = max(cfg.min_lr, cfg.lr * (1.0 - seen_tokens / total_tokens))
            for gparam in opt.param_groups:
                gparam["lr"] = lr
            for s in range(0, ctr.numel(), cfg.batch_size):
                cb = ctr[s:s + cfg.batch_size]
                xb = ctx[s:s + cfg.batch_size]
                nb = torch.searchsorted(
                    cdf, torch.rand(cb.numel(), cfg.negative, device=dev, generator=gen)
                ).clamp_(max=num_nodes - 1)
                v_w = W_in[cb]                       # (B,d)
                v_c = W_out[xb]                      # (B,d)
                v_n = W_out[nb]                      # (B,K,d)
                s_pos = (v_w * v_c).sum(-1)
                s_neg = torch.bmm(v_n, v_w.unsqueeze(2)).squeeze(2)
                if cfg.max_exp and np.isfinite(cfg.max_exp):
                    # word2vec MAX_EXP: a pair whose dot product is already
                    # outside [-6, 6] contributes no update at all.
                    s_pos = torch.where(s_pos.abs() <= cfg.max_exp, s_pos, s_pos.detach())
                    s_neg = torch.where(s_neg.abs() <= cfg.max_exp, s_neg, s_neg.detach())
                loss = -(F.logsigmoid(s_pos) + F.logsigmoid(-s_neg).sum(1)).sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                losses.append(float(loss.detach()) / max(1, cb.numel()))
        if verbose:
            print(f"[rwalk-sgns] epoch {ep+1}/{cfg.epochs} pairs={npairs} "
                  f"lr={lr:.5f} loss/pair={float(np.mean(losses)):.4f}")

    Z = W_in.detach()
    if cfg.normalize:
        Z = Z / Z.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return Z.cpu().numpy().astype(np.float32)
