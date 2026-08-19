#!/usr/bin/env python
"""T2.2d -- diagnose the embedding directly, bypassing retrieval entirely.

Two questions, both asked of {x_v} alone (no adapter, no ANN index, no gate):

  1. EDGE RECONSTRUCTION. For every is-a edge (p, c) rank all candidate nodes by
     d(x_c, .) and record where the true parent p lands. Reported separately for
     the edges the model was TRAINED on and for the HELD-OUT edges. With one
     gold parent per (edge, direction) query, average precision collapses to the
     reciprocal rank, so MAP == MRR here; both names are kept in the CSV to
     avoid ambiguity.

     Ranking is "filtered" in the usual KG-completion sense: the child itself and
     every OTHER true parent of that child are removed from the candidate list,
     so a model is not punished for ranking a different correct parent first.

  2. DISTORTION. |P| sampled node pairs, learned d(x_u, x_v) vs undirected
     graph shortest-path distance d_G(u, v). Spearman rho is the scale-free
     reading; average distortion is reported both raw and after fitting the one
     global scale s that minimises mean |s*d/d_G - 1|, because a hyperbolic
     embedding is only defined up to scale.

The point of the split in (1): if the training-edge MAP keeps climbing with d
while the held-out-edge MAP and the distortion saturate, then the extra
dimensions are buying memorisation of the specific edges in L_hier, not a better
hierarchy representation.

Both diagnostics are run on every memtest run directory, so the `full`
(no-holdout) runs act as the control: there the "held-out" edges were in fact
trained on, and their MAP should track the training-edge MAP exactly.

Usage:
  python exp_basic/t22d_embedding_diagnostics.py [--memtest_root data_R1/memtest]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hyem.eval.stats import bootstrap_ci
from hyem.models.geometry import pair_distance_fn, pairwise_distance_fn

SUB = "5000_seed0"
NAME_RE = re.compile(r"^(hpo|do)_(full|holdout|inductive)_d(\d+)$")
N_SRC = 200          # BFS sources for the distortion pair sample
N_TGT_PER_SRC = 100  # targets sampled per source
PAIR_SEED = 12345


# ---------------------------------------------------------------- distances --
def _dist_matrix_rows(X: np.ndarray, rows: np.ndarray, geometry: str,
                      device: str, chunk: int = 256) -> np.ndarray:
    """d(X[rows], X) as a (len(rows), N) float32 matrix."""
    fn = pairwise_distance_fn(geometry)
    Xt = torch.tensor(X, dtype=torch.float32, device=device)
    out = np.empty((rows.size, X.shape[0]), dtype=np.float32)
    for i in range(0, rows.size, chunk):
        r = torch.as_tensor(rows[i:i + chunk], device=device)
        with torch.no_grad():
            d = fn(Xt[r], Xt)
        out[i:i + chunk] = d.cpu().numpy()
    return out


# ------------------------------------------------------- edge reconstruction --
def edge_reconstruction(X: np.ndarray, edges: np.ndarray, parents_of: dict,
                        geometry: str, device: str) -> dict:
    """Filtered rank of the true parent when ranking all nodes by d(x_child, .).

    Returns per-edge arrays so the caller can bootstrap them.
    """
    if edges.shape[0] == 0:
        return {"rr": np.zeros(0), "hits1": np.zeros(0), "hits10": np.zeros(0),
                "rank": np.zeros(0)}
    children = edges[:, 1]
    uniq_c, inv = np.unique(children, return_inverse=True)
    D = _dist_matrix_rows(X, uniq_c, geometry, device)   # (U, N)

    ranks = np.empty(edges.shape[0], dtype=np.float64)
    for e in range(edges.shape[0]):
        p, c = int(edges[e, 0]), int(edges[e, 1])
        d = D[inv[e]]
        d_p = d[p]
        # filtered: mask the child itself and every OTHER gold parent of c
        mask = np.zeros(d.shape[0], dtype=bool)
        mask[c] = True
        for q in parents_of.get(c, ()):
            if q != p:
                mask[q] = True
        # rank = 1 + #{v : d(v) < d(p)} among unmasked v (ties -> optimistic
        # count of strictly-closer nodes, standard for this diagnostic)
        closer = np.count_nonzero((d < d_p) & (~mask))
        ranks[e] = closer + 1.0
    return {"rr": 1.0 / ranks,
            "hits1": (ranks <= 1).astype(np.float64),
            "hits10": (ranks <= 10).astype(np.float64),
            "rank": ranks}


# ------------------------------------------------------------- graph metric --
def sample_pairs(num_nodes: int, edges: np.ndarray, seed: int = PAIR_SEED):
    """BFS on the UNDIRECTED is-a graph from N_SRC random sources; from each,
    sample up to N_TGT_PER_SRC reachable targets uniformly at random.

    Sampling reachable targets (rather than uniform node pairs) is required
    because the induced subset graph is not connected -- uniform pairs would be
    dominated by infinite d_G.
    """
    adj = [[] for _ in range(num_nodes)]
    for p, c in edges:
        adj[int(p)].append(int(c))
        adj[int(c)].append(int(p))
    rng = np.random.default_rng(seed)
    deg = np.array([len(a) for a in adj])
    cand_src = np.flatnonzero(deg > 0)
    src = rng.choice(cand_src, size=min(N_SRC, cand_src.size), replace=False)

    U, V, G = [], [], []
    for s in src:
        dist = np.full(num_nodes, -1, dtype=np.int32)
        dist[s] = 0
        dq = deque([int(s)])
        while dq:
            u = dq.popleft()
            for w in adj[u]:
                if dist[w] < 0:
                    dist[w] = dist[u] + 1
                    dq.append(w)
        reach = np.flatnonzero(dist > 0)
        if reach.size == 0:
            continue
        tgt = rng.choice(reach, size=min(N_TGT_PER_SRC, reach.size), replace=False)
        U.append(np.full(tgt.size, int(s), dtype=np.int64))
        V.append(tgt.astype(np.int64))
        G.append(dist[tgt].astype(np.float64))
    return np.concatenate(U), np.concatenate(V), np.concatenate(G)


def distortion(X: np.ndarray, u: np.ndarray, v: np.ndarray, dg: np.ndarray,
               geometry: str, device: str) -> dict:
    fn = pair_distance_fn(geometry)   # elementwise, so no (n,n) matrix is built
    Xt = torch.tensor(X, dtype=torch.float32, device=device)
    dh = np.empty(u.size, dtype=np.float64)
    step = 20000
    for i in range(0, u.size, step):
        a = torch.as_tensor(u[i:i + step], device=device)
        b = torch.as_tensor(v[i:i + step], device=device)
        with torch.no_grad():
            d = fn(Xt[a], Xt[b])
        dh[i:i + step] = d.double().cpu().numpy()

    ratio = dh / dg
    raw = float(np.mean(np.abs(ratio - 1.0)))
    # one global scale s minimising mean |s*ratio - 1|: weighted median of 1/ratio
    r = ratio[ratio > 0]
    if r.size:
        w = r / r.sum()
        o = np.argsort(1.0 / r)
        cw = np.cumsum(w[o])
        s_star = float((1.0 / r)[o][np.searchsorted(cw, 0.5)])
    else:
        s_star = 1.0
    scaled = float(np.mean(np.abs(s_star * ratio - 1.0)))

    from scipy.stats import spearmanr, pearsonr
    rho = float(spearmanr(dh, dg).statistic)
    pear = float(pearsonr(dh, dg).statistic)
    return {"n_pairs": int(u.size), "avg_distortion_raw": raw,
            "scale_star": s_star, "avg_distortion_scaled": scaled,
            "spearman": rho, "pearson": pear,
            "mean_dH": float(dh.mean()), "mean_dG": float(dg.mean())}


# -------------------------------------------------------------------- main ----
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--memtest_root", default="data_R1/memtest")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--embedding", default="u_hyem")
    args = ap.parse_args()

    root = Path(args.memtest_root)
    cfg_dirs = sorted(p for p in root.iterdir()
                      if p.is_dir() and NAME_RE.match(p.name) and (p / "timing.json").exists())
    if not cfg_dirs:
        raise SystemExit(f"no run directories under {root}")

    map_rows, dist_rows = [], []
    pair_cache: dict[str, tuple] = {}

    def random_map(n: int) -> float:
        """MRR of a uniformly random ranking over n candidates, for reference."""
        return float(np.mean(1.0 / np.arange(1, n + 1)))

    for cdir in cfg_dirs:
        ds, proto, dim = NAME_RE.match(cdir.name).groups()
        dim = int(dim)
        run = cdir / ds / SUB
        X = np.load(run / f"{args.embedding}.npy").astype(np.float32)
        num_nodes = X.shape[0]
        geometry = json.loads((run / "train_embeddings_config.json").read_text())["base"].get(
            "geometry", "lorentz")

        edges_all = pd.read_csv(run / "edges.csv")[["parent", "child"]].values.astype(np.int64)
        with open(run / "splits.json", encoding="utf-8") as f:
            splits = json.load(f)
        with open(run / "node2idx.json", encoding="utf-8") as f:
            node2idx = json.load(f)
        test_idx = np.array(sorted(int(node2idx[n]) for n in splits["test"] if n in node2idx))

        # The held-out set is defined ONCE, by the T2.2b rule (child in test), so
        # the same edges are scored in every protocol. In `full` runs those edges
        # were still trained on -- that is the control.
        held_ref = np.isin(edges_all[:, 1], test_idx)
        if proto == "full":
            trained = np.ones(edges_all.shape[0], dtype=bool)
        elif proto == "holdout":
            trained = ~held_ref
        else:  # inductive: also drops edges whose PARENT is a test node
            trained = ~(held_ref | np.isin(edges_all[:, 0], test_idx))

        parents_of: dict[int, list[int]] = {}
        for p, c in edges_all:
            parents_of.setdefault(int(c), []).append(int(p))

        # Held-out edges split by whether their CHILD kept any structural
        # supervision at all. Under child_test every test node loses all of its
        # incoming edges, so its x_v is trainable only if it is the PARENT of
        # some retained edge. For the rest x_v never receives a gradient and
        # stays at initialisation, which makes their reconstruction score
        # trivially ~random -- reporting them mixed in would overstate the case.
        # The `_sup` bucket is the honest test: the child HAS a learned
        # coordinate, the specific edge (p,c) was simply never optimised.
        deg_tr = np.zeros(num_nodes, dtype=np.int64)
        if trained.any():
            np.add.at(deg_tr, edges_all[trained].reshape(-1), 1)
        child_sup = deg_tr[edges_all[:, 1]] > 0

        for label, sel in (("train_edge", trained & ~held_ref),
                           ("heldout_edge", held_ref),
                           ("heldout_edge_child_sup", held_ref & child_sup),
                           ("heldout_edge_child_unsup", held_ref & ~child_sup)):
            res = edge_reconstruction(X, edges_all[sel], parents_of, geometry, args.device)
            for metric, vals in (("MAP", res["rr"]), ("hits1", res["hits1"]),
                                 ("hits10", res["hits10"])):
                e = bootstrap_ci(vals)
                map_rows.append({
                    "dataset": ds, "protocol": proto, "dim": dim, "edge_set": label,
                    "metric": metric, "n": e.n, "mean": e.mean, "lo": e.lo, "hi": e.hi,
                    "trained_on": bool(label == "train_edge" or proto == "full"),
                    "median_rank": float(np.median(res["rank"])) if res["rank"].size else float("nan"),
                    "random_MAP_ref": random_map(num_nodes),
                })
            print(f"  {cdir.name:24s} {label:13s} n={res['rr'].size:5d} "
                  f"MAP={res['rr'].mean() if res['rr'].size else float('nan'):.4f}")

        # ---- distortion: pair sample depends only on the FULL graph, so it is
        # identical across protocols and dims of a dataset.
        if ds not in pair_cache:
            pair_cache[ds] = sample_pairs(num_nodes, edges_all)
        u, v, dg = pair_cache[ds]
        d = distortion(X, u, v, dg, geometry, args.device)
        dist_rows.append({"dataset": ds, "protocol": proto, "dim": dim,
                          "embedding": args.embedding, "geometry": geometry,
                          "n_src": N_SRC, "n_tgt_per_src": N_TGT_PER_SRC,
                          "pair_seed": PAIR_SEED, **d})
        print(f"  {cdir.name:24s} distortion raw={d['avg_distortion_raw']:.3f} "
              f"scaled={d['avg_distortion_scaled']:.3f} spearman={d['spearman']:.3f}")

    pd.DataFrame(map_rows).to_csv(root / "edge_reconstruction_map.csv", index=False)
    pd.DataFrame(dist_rows).to_csv(root / "distortion.csv", index=False)
    print(f"\nwrote {len(map_rows)} rows -> {root/'edge_reconstruction_map.csv'}")
    print(f"wrote {len(dist_rows)} rows -> {root/'distortion.csv'}")


if __name__ == "__main__":
    main()
