#!/usr/bin/env python
"""T2.19 -- drop a random-walk structural embedding into an existing run dir.

HOW THIS STAYS ALIGNED WITH THE OTHER TWO FAMILIES

`scripts/04_train_embeddings.py` is NOT modified (three agents share it). A
random-walk cell instead runs the *unmodified* step 04 exactly as a
margin-ranking cell does, and this script then replaces `u_hyem.npy` -- the
array every downstream stage reads as "the structural embedding" -- with the
random-walk embedding. Consequences, all of them desirable:

  * `edges.csv` / `edges_train.csv`, `u_noR.npy`, `z_euckg.npy`,
    `gate_linear.pt` and `adapter_euckg.pt` are produced by the SAME command
    with the SAME seed in the random-walk cell and in the margin-twin cell, and
    are therefore bit-for-bit identical. The TransE-style comparison arm is
    literally the same object in both cells (verified by
    `t219_verify_alignment.py`).
  * steps 05, 06, 07 and 12 run unmodified, so the adapter architecture and
    objective, the HNSW settings, the candidate pooling, the reranker and the
    evaluation are the same lines of code for all three families.
  * the margin-ranking embedding step 04 produced is preserved as
    `u_margin.npy`, so a random-walk cell still carries its own twin for
    inspection.

The edge set fed to the walks is `edges_train.csv` when step 04 wrote one
(i.e. under a holdout protocol) and `edges.csv` otherwise -- byte-identical to
what the twin's loss saw.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hyem.models.randomwalk import RandomWalkConfig, train_randomwalk_embeddings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["hpo", "do", "go", "mesh"])
    ap.add_argument("--subset_size", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0, help="subset seed; names the run dir")
    ap.add_argument("--train_seed", type=int, default=None)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--dim", type=int, default=32)
    # Published defaults; exposed only so they can be RECORDED, not tuned.
    ap.add_argument("--num_walks", type=int, default=10)
    ap.add_argument("--walk_length", type=int, default=80)
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--negative", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=0.025)
    ap.add_argument("--min_lr", type=float, default=1e-4)
    ap.add_argument("--ns_exponent", type=float, default=0.75)
    ap.add_argument("--directed_walks", action="store_true",
                    help="follow is-a only parent->child (diagnostic; not the reported family)")
    ap.add_argument("--no_normalize", action="store_true",
                    help="skip the L2 normalisation (the `rwalkraw` robustness arm)")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    train_seed = args.seed if args.train_seed is None else args.train_seed
    root = Path(args.data_dir) / args.dataset / f"{args.subset_size}_seed{args.seed}"
    if "data/processed" in str(root.resolve()):
        raise SystemExit("refusing to write into the frozen R0 directory data/processed")

    # --- the edge set: exactly what step 04's loss saw -----------------------
    holdout_path = root / "edge_holdout.json"
    train_edges_path = root / "edges_train.csv"
    if train_edges_path.exists():
        edges_file, holdout = train_edges_path, json.loads(
            holdout_path.read_text(encoding="utf-8"))["edge_holdout"]
    else:
        edges_file, holdout = root / "edges.csv", "none"
    edges = pd.read_csv(edges_file)[["parent", "child"]].values.astype(np.int64)
    num_nodes = sum(1 for _ in open(root / "node_ids.txt", encoding="utf-8"))

    cfg = RandomWalkConfig(
        dim=args.dim, num_walks=args.num_walks, walk_length=args.walk_length,
        window=args.window, negative=args.negative, epochs=args.epochs,
        lr=args.lr, min_lr=args.min_lr, ns_exponent=args.ns_exponent,
        undirected=not args.directed_walks, normalize=not args.no_normalize,
        device=args.device, seed=train_seed,
    )
    print(f"== T2.19 random-walk embeddings (d={cfg.dim}) ==")
    print(f"   edges: {edges_file.name} ({edges.shape[0]} rows, holdout={holdout})")
    Z = train_randomwalk_embeddings(num_nodes, edges, cfg)
    assert Z.shape == (num_nodes, cfg.dim)

    # --- install it as THE structural embedding of this run ------------------
    u_hyem = root / "u_hyem.npy"
    margin = root / "u_margin.npy"
    if not margin.exists():
        if not u_hyem.exists():
            raise SystemExit(f"{u_hyem} missing -- run scripts/04_train_embeddings.py first")
        np.save(margin, np.load(u_hyem))
    np.save(root / "u_rwalk.npy", Z)
    # os.replace rather than np.save-in-place: u_hyem.npy must never be written
    # THROUGH a hard link into a shared base directory.
    tmp = root / "_u_hyem_tmp.npy"
    np.save(tmp, Z)
    os.replace(tmp, u_hyem)

    r = np.linalg.norm(Z, axis=1)
    manifest = {
        **cfg.__dict__,
        "family": "rwalk" if cfg.normalize else "rwalk_raw",
        "dataset": args.dataset, "subset_seed": int(args.seed), "train_seed": int(train_seed),
        "edges_file": edges_file.name, "n_edges": int(edges.shape[0]),
        "edge_holdout": holdout, "num_nodes": int(num_nodes),
        "gensim_available": False,
        "radius": {"min": float(r.min()), "mean": float(r.mean()),
                   "p95": float(np.percentile(r, 95)), "max": float(r.max())},
    }
    (root / "rwalk_config.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[done] u_hyem.npy <- random-walk embedding; margin twin kept at u_margin.npy")
    print(f"[radius] min={r.min():.3f} mean={r.mean():.3f} max={r.max():.3f}")


if __name__ == "__main__":
    main()
