"""T2.15 addendum -- T2.16's recoverability decomposition, run on the T2.15
full-ontology cells over ALL seeds.

Verbatim copy of data_R1/recov/t216_extract.py with one change: in the
non-5k branch SEEDS now comes from $T216_SEEDS instead of being pinned to
[0]. Nothing is written under data_R1/recov/; the output path is argv[1].

Original header follows.

T2.16 -- recoverability decomposition, extended coverage.

Coverage: geometry in {lorentz, euclidean} x dataset in {hpo, do} x seed in {0,1,2}
          x dim in {32,64,128,256}   (48 cells), all at the 5k scale.

For every cell this script emits *per-item* arrays (not just means) so that the
downstream bootstrap can resample queries / nodes and propagate the uncertainty
through the multiplicative decomposition.  Nothing is written outside
data_R1/recov/.

Reuses the implementations of data_R1/theory/t23_probe.py (entity-side oracle,
nearest-neighbour spacing, query-side end-to-end) and t23_ridge.py (closed-form
ridge probe), generalised over the geometry switch of src/hyem/models/geometry.py.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

ROOT = "CAST_ROOT/code_HyEm"
OUT = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/data_R1/recov/cells_raw.npz"

MODE = os.environ.get("T216_MODE", "5k")
GEOMS = ["lorentz", "euclidean"]

if MODE == "5k":
    DIMS = [32, 64, 128, 256]
    SEEDS = [int(s) for s in os.environ.get("T216_SEEDS", "0,1,2").split(",")]
    DSETS = ["hpo", "do"]
    SUBSET = 5000

    def cell_dir(geom, ds, d, seed):
        """seed 0 reuses the frozen T2.1 cells; seeds 1/2 are the T2.16 replicates."""
        if seed == 0:
            return f"{ROOT}/data_R1/geomctl/{geom}_{ds}_dim{d}/{ds}/{SUBSET}_seed{seed}"
        return f"{ROOT}/data_R1/recov/cells/{geom}_{ds}_dim{d}_seed{seed}/{ds}/{SUBSET}_seed{seed}"

    def base_dir(ds, seed):
        if seed == 0:
            return f"{ROOT}/data_R1/probe/_base/{ds}/{SUBSET}_seed{seed}"
        return f"{ROOT}/data_R1/recov/_base/{ds}/{SUBSET}_seed{seed}"
else:
    # READ-ONLY opportunistic use of another agent's data_R1/fullscale artifacts.
    # We never create anything there and never block on it.
    DIMS = [32, 256]
    SEEDS = [int(s) for s in os.environ.get("T216_SEEDS", "0").split(",")]
    DSETS = [d for d in os.environ.get("T216_DSETS", "do").split(",")]
    SUBSET = 20000

    def cell_dir(geom, ds, d, seed):
        return (f"{ROOT}/data_R1/fullscale/{ds}_{geom}_full_d{d}_s{seed}/"
                f"{ds}/{SUBSET}_seed{seed}")

    def base_dir(ds, seed):
        return f"{ROOT}/data_R1/fullscale/_base/{ds}/{SUBSET}_seed{seed}"


# ---------------------------------------------------------------- geometry ---
def acosh(x):
    x = torch.clamp(x, min=1.0 + 1e-7)
    return torch.log(x + torch.sqrt(x * x - 1.0))


def pdist_lorentz(U, V):
    ru = torch.linalg.norm(U, dim=-1)
    rv = torch.linalg.norm(V, dim=-1)
    denom = torch.clamp(ru[:, None] * rv[None, :], min=1e-9)
    cos = torch.clamp((U @ V.t()) / denom, -1.0, 1.0)
    a = (torch.cosh(ru)[:, None] * torch.cosh(rv)[None, :]
         - torch.sinh(ru)[:, None] * torch.sinh(rv)[None, :] * cos)
    return acosh(a)


def pdist_euclidean(U, V):
    return torch.cdist(U, V, p=2)


def pdist_fn(geom):
    return pdist_lorentz if geom == "lorentz" else pdist_euclidean


# ------------------------------------------------------------------- ranks ---
def ranks_of_targets(Q, U, pdist, targets, exclude, dev, block=256):
    """For each query row i: rank (1-based) of the best target in targets[i],
    among all N entities, after removing exclude[i] (or -1 for none).
    Returns (int64 rank array, mask of rows that had at least one target)."""
    N = U.shape[0]
    out = np.full(Q.shape[0], -1, dtype=np.int64)
    for s in range(0, Q.shape[0], block):
        e = min(s + block, Q.shape[0])
        Dm = pdist(Q[s:e], U)
        rows = torch.arange(e - s, device=dev)
        ex = torch.tensor(exclude[s:e], device=dev)
        valid = ex >= 0
        if valid.any():
            Dm[rows[valid], ex[valid]] = float("inf")
        order = torch.argsort(Dm, dim=1)
        rank_of = torch.empty_like(order)
        rank_of.scatter_(1, order, torch.arange(N, device=dev).expand(e - s, N))
        rk = rank_of.cpu().numpy()
        for j in range(e - s):
            t = targets[s + j]
            if t:
                out[s + j] = int(min(rk[j, p] for p in t)) + 1
        del Dm, order, rank_of
    return out


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    store = {}
    meta = {}
    for ds in DSETS:
        for seed in SEEDS:
            bd = base_dir(ds, seed)
            node_ids = [l.strip() for l in open(f"{bd}/node_ids.txt")]
            node2idx = {n: i for i, n in enumerate(node_ids)}
            parents = json.load(open(f"{bd}/parents.json"))
            N = len(node_ids)
            qh = [json.loads(l) for l in open(f"{bd}/queries_test.jsonl")]
            qh = [q for q in qh if q["type"] == "QH" and q.get("focus_id") in node2idx]
            qids = [l.strip() for l in open(f"{bd}/query_ids_test.txt")]
            qid2row = {q: i for i, q in enumerate(qids)}
            emb_q = np.load(f"{bd}/emb_queries_test.npy")
            rows_q = np.array([qid2row[q["qid"]] for q in qh])
            focus = np.array([node2idx[q["focus_id"]] for q in qh], dtype=np.int64)
            pos = [[node2idx[p] for p in q["pos_ids"] if p in node2idx] for q in qh]
            keep = np.array([len(p) > 0 for p in pos])
            E = torch.from_numpy(emb_q[rows_q]).float().to(dev)

            # ---- node split for the ridge probe: 64 / 16 / 20 train/val/test ----
            X = np.load(f"{bd}/emb_nodes.npy").astype(np.float64)
            Xa = np.hstack([X, np.ones((N, 1))])
            rng = np.random.default_rng(0)
            perm = rng.permutation(N)
            n_tr, n_va = int(0.64 * N), int(0.16 * N)
            i_tr, i_va, i_te = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]
            # T2.3-comparable 80/20 split (lambda picked on the reported set)
            i_tr80, i_te80 = perm[: int(0.8 * N)], perm[int(0.8 * N):]

            meta[f"{ds}|{seed}"] = dict(N=N, n_qh=int(keep.sum()), n_ridge_test=len(i_te))

            for geom in GEOMS:
                pdist = pdist_fn(geom)
                for d in DIMS:
                    cd = cell_dir(geom, ds, d, seed)
                    U = torch.from_numpy(np.load(f"{cd}/u_hyem.npy")).float().to(dev)
                    key = f"{geom}|{ds}|{d}|{seed}"

                    # ---- nearest-neighbour spacing over all N nodes ----
                    nn = torch.empty(N, device=dev)
                    for s in range(0, N, 512):
                        e = min(s + 512, N)
                        Dm = pdist(U[s:e], U)
                        Dm[torch.arange(e - s, device=dev),
                           torch.arange(s, e, device=dev)] = float("inf")
                        nn[s:e] = Dm.min(dim=1).values
                        del Dm
                    nn_np = nn.cpu().numpy()

                    # ---- entity-side oracle: query point = focus entity's own coord ----
                    r_or = ranks_of_targets(U[torch.from_numpy(focus).to(dev)], U, pdist,
                                            pos, focus, dev)
                    # ---- end-to-end: query point = linear adapter applied to text ----
                    sd = torch.load(f"{cd}/adapter_hyem.pt", map_location=dev)
                    W, b = sd["linear.weight"], sd["linear.bias"]
                    Uq = E @ W.t() + b
                    r_e2e = ranks_of_targets(Uq, U, pdist, pos, focus, dev)
                    r_e2e_nx = ranks_of_targets(Uq, U, pdist, pos,
                                                np.full(len(pos), -1, dtype=np.int64), dev)

                    # ---- closed-form ridge probe (no SGD) ----
                    Un = np.load(f"{cd}/u_hyem.npy").astype(np.float64)

                    def fit(tr, sel, lams=(1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)):
                        A, Bm = Xa[tr], Un[tr]
                        G = A.T @ A
                        AB = A.T @ Bm
                        best = (None, -1e18, None)
                        for lam in lams:
                            Wr = np.linalg.solve(G + lam * np.eye(A.shape[1]), AB)
                            P = Xa[sel] @ Wr
                            r2 = 1 - ((P - Un[sel]) ** 2).sum() / (
                                (Un[sel] - Un[sel].mean(0)) ** 2).sum()
                            if r2 > best[1]:
                                best = (lam, r2, Wr)
                        return best

                    lam, _, Wr = fit(i_tr, i_va)                 # lambda chosen on val
                    P_te = Xa[i_te] @ Wr
                    ss_res = ((P_te - Un[i_te]) ** 2).sum(1)
                    mu = Un[i_te].mean(0)
                    ss_tot = ((Un[i_te] - mu) ** 2).sum(1)
                    lam80, r2_80, _ = fit(i_tr80, i_te80)        # T2.3-comparable

                    Pt = torch.from_numpy(P_te).float().to(dev)
                    Ut = U[torch.from_numpy(i_te).to(dev)]
                    resid = torch.diagonal(pdist(Pt, Ut)).cpu().numpy()
                    # ridge-probe retrieval: parent of the held-out node from P_te
                    pos_te = [[node2idx[p] for p in parents.get(node_ids[v], [])
                               if p in node2idx] for v in i_te]
                    r_ridge = ranks_of_targets(Pt, U, pdist, pos_te,
                                               np.asarray(i_te, dtype=np.int64), dev)

                    store[key] = dict(
                        nn=nn_np.astype(np.float32),
                        rank_oracle=r_or, rank_e2e=r_e2e, rank_e2e_nofocus=r_e2e_nx,
                        keep=keep,
                        ridge_ss_res=ss_res, ridge_ss_tot=ss_tot,
                        ridge_resid=resid.astype(np.float64),
                        rank_ridge=r_ridge,
                        u_norm=np.linalg.norm(Un, axis=1),
                        scalars=np.array([lam, lam80, r2_80], dtype=np.float64),
                    )
                    print(key, "oracle_h10=%.4f e2e_h10=%.4f R2_80=%.4f eps=%.4f delta=%.4f"
                          % ((r_or[keep] <= 10).mean(), (r_e2e[keep] <= 10).mean(),
                             r2_80, np.median(nn_np), np.median(resid)), flush=True)
                    del U, Uq
                    if dev == "cuda":
                        torch.cuda.empty_cache()

    flat = {}
    for k, v in store.items():
        for name, arr in v.items():
            flat[f"{k}||{name}"] = arr
    np.savez_compressed(OUT, meta=json.dumps(meta), **flat)
    print("wrote", OUT)


main()
