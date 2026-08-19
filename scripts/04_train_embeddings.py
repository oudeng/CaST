#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hyem.models.train_graph import GraphTrainConfig, train_euclidean_graph_embeddings, train_hyperbolic_graph_embeddings
from hyem.utils import ensure_dir, set_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, required=True, choices=["hpo", "do", "go", "mesh"])
    ap.add_argument("--subset_size", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data_dir", type=str, default="data/processed")

    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--neg_k", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--margin", type=float, default=1.0)

    ap.add_argument("--radius_budget", type=float, default=3.0)
    ap.add_argument("--weight_radius", type=float, default=0.1)

    # R1 (decision D5): lambda_text of the paper's objective
    #   L = L_hier + lambda_text * L_text + lambda_R * L_R   (HyEm_main_R0.tex:318)
    # R0 hard-coded lambda_text = 0 by simply not implementing L_text. Default
    # stays 0.0 so existing runs reproduce bit-for-bit.
    ap.add_argument("--lambda_text", type=float, default=0.0)
    ap.add_argument("--text_temperature", type=float, default=1.0)

    # R1 (task T2.2): structural-supervision holdout.
    #   none        R0 behaviour -- the ENTIRE edges.csv feeds L_hier, so every
    #               test Q-H query's gold edge (parent(v), v) is a training
    #               sample (T2.2a measured this at 100.0%). Purely transductive.
    #   child_test  T2.2b -- drop every is-a edge whose CHILD is a test-split
    #               node. Test nodes stay in the graph and may still appear as
    #               the parent of a train node.
    #   node_test   T2.2c -- drop every is-a edge touching a test-split node at
    #               either end, i.e. remove test nodes from the training graph.
    # The filter is applied AFTER edges.csv is read and BEFORE any loss, so it
    # removes the edge from the rank term and the radial term alike, and the
    # SAME filtered array is handed to u_hyem / u_noR / z_euckg.
    ap.add_argument("--edge_holdout", type=str, default="none",
                    choices=["none", "child_test", "node_test"])

    # R1 (task T2.1): the capacity-matched geometry control. "euclidean" trains
    # the SAME model with ||z_p - z_c||_2 in place of the Lorentz distance --
    # same ranking/radial/budget terms, same optimizer, same init, same RNG
    # stream. It is NOT the same thing as z_euckg (R0's TransE-style baseline,
    # which drops the radial and budget terms), which is still trained below.
    ap.add_argument("--geometry", type=str, default="lorentz", choices=["lorentz", "euclidean"])
    # R1 (task T2.14): the *training* seed, decoupled from the *subset* seed.
    #   --seed        selects the data: it named the BFS subset sample in
    #                 01_build_subset.py and it names the run directory. Changing
    #                 it changes WHICH CONCEPTS EXIST.
    #   --train_seed  seeds init / negative sampling / batch shuffling only.
    # Defaults to --seed, so every pre-T2.14 command line is bit-for-bit
    # unchanged. The run directory is always keyed on --seed.
    ap.add_argument("--train_seed", type=int, default=None)
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    train_seed = args.seed if args.train_seed is None else args.train_seed
    set_seed(train_seed)

    root = Path(args.data_dir) / args.dataset / f"{args.subset_size}_seed{args.seed}"
    ensure_dir(root)
    edges_path = root / "edges.csv"
    if not edges_path.exists():
        raise FileNotFoundError(f"Missing {edges_path}. Run 01_build_subset.py first.")

    edges_all = pd.read_csv(edges_path)[["parent", "child"]].values.astype(np.int64)
    num_nodes = sum(1 for _ in open(root / "node_ids.txt", "r", encoding="utf-8"))

    # --- structural-supervision holdout (T2.2b / T2.2c) ----------------------
    # `edges` is what the loss sees; `edges_all` stays around only for the
    # manifest. With --edge_holdout none this is the identity and no RNG is
    # touched, so R0 runs still reproduce bit-for-bit.
    edges = edges_all
    held_mask = np.zeros(edges_all.shape[0], dtype=bool)
    if args.edge_holdout != "none":
        with open(root / "splits.json", "r", encoding="utf-8") as f:
            splits = json.load(f)
        with open(root / "node2idx.json", "r", encoding="utf-8") as f:
            node2idx = json.load(f)
        test_idx = np.array(sorted(int(node2idx[n]) for n in splits["test"] if n in node2idx),
                            dtype=np.int64)
        child_is_test = np.isin(edges_all[:, 1], test_idx)
        parent_is_test = np.isin(edges_all[:, 0], test_idx)
        held_mask = child_is_test if args.edge_holdout == "child_test" else (child_is_test | parent_is_test)
        edges = edges_all[~held_mask]
        if edges.shape[0] == 0:
            raise ValueError("holdout removed every edge")
        deg = np.zeros(num_nodes, dtype=np.int64)
        np.add.at(deg, edges.reshape(-1), 1)
        manifest = {
            "edge_holdout": args.edge_holdout,
            "n_edges_total": int(edges_all.shape[0]),
            "n_edges_train": int(edges.shape[0]),
            "n_edges_heldout": int(held_mask.sum()),
            "frac_heldout": float(held_mask.mean()),
            "n_test_nodes": int(test_idx.size),
            "n_nodes_no_supervision": int((deg == 0).sum()),
            "n_test_nodes_no_supervision": int((deg[test_idx] == 0).sum()),
        }
        pd.DataFrame(edges_all[held_mask], columns=["parent", "child"]).to_csv(
            root / "edges_heldout.csv", index=False)
        pd.DataFrame(edges, columns=["parent", "child"]).to_csv(
            root / "edges_train.csv", index=False)
        with open(root / "edge_holdout.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        print(f"[holdout] mode={args.edge_holdout}  |E|={manifest['n_edges_total']} -> "
              f"{manifest['n_edges_train']} (dropped {manifest['n_edges_heldout']}, "
              f"{manifest['frac_heldout']:.1%});  nodes with no retained edge: "
              f"{manifest['n_nodes_no_supervision']} "
              f"(of which test: {manifest['n_test_nodes_no_supervision']})")

    base_cfg = GraphTrainConfig(
        dim=args.dim,
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        neg_k=args.neg_k,
        margin=args.margin,
        radius_budget=args.radius_budget,
        weight_radius=args.weight_radius,
        weight_text=args.lambda_text,
        text_temperature=args.text_temperature,
        geometry=args.geometry,
        device=args.device,
    )

    # Frozen node text embeddings e_v, only needed when lambda_text > 0.
    text_emb = None
    if args.lambda_text > 0:
        emb_path = root / "emb_nodes.npy"
        if not emb_path.exists():
            raise FileNotFoundError(f"--lambda_text>0 needs {emb_path}. Run 03_encode_text.py first.")
        text_emb = np.load(emb_path).astype(np.float32)
        if text_emb.shape[0] != num_nodes:
            raise ValueError(f"emb_nodes has {text_emb.shape[0]} rows but graph has {num_nodes} nodes")

    print(f"\n== Train graph embeddings (geometry={args.geometry}, with radius budget) ==")
    u_hyem = train_hyperbolic_graph_embeddings(num_nodes, edges, base_cfg, text_emb=text_emb)
    np.save(root / "u_hyem.npy", u_hyem)

    print(f"\n== Train graph embeddings (geometry={args.geometry}, no radius control) ==")
    cfg_noR = GraphTrainConfig(**{**base_cfg.__dict__})
    cfg_noR.weight_radius = 0.0
    cfg_noR.radius_budget = 1e9
    # The noR arm exists to show what happens *without* radius control; keep it
    # at the R0 objective so it stays a clean reference point.
    cfg_noR.weight_text = 0.0
    u_noR = train_hyperbolic_graph_embeddings(num_nodes, edges, cfg_noR)
    np.save(root / "u_noR.npy", u_noR)

    print("\n== Train Euclidean graph embeddings baseline ==")
    z_euc = train_euclidean_graph_embeddings(num_nodes, edges, base_cfg)
    np.save(root / "z_euckg.npy", z_euc)

    with open(root / "train_embeddings_config.json", "w", encoding="utf-8") as f:
        json.dump({"base": base_cfg.__dict__, "noR": cfg_noR.__dict__,
                   "seed": int(args.seed), "train_seed": int(train_seed)}, f, indent=2)

    # The radius budget R is the paper's whole indexability argument. Any change
    # to the objective (notably lambda_text > 0) could buy accuracy by letting
    # ||log0(x_v)|| drift past R, so record the distribution every time.
    def _radius_stats(u: np.ndarray, budget: float) -> dict:
        r = np.linalg.norm(u, axis=1)
        return {
            "n": int(r.size), "radius_budget": float(budget),
            "min": float(r.min()), "mean": float(r.mean()), "p50": float(np.percentile(r, 50)),
            "p95": float(np.percentile(r, 95)), "p99": float(np.percentile(r, 99)),
            "max": float(r.max()),
            "n_exceed": int((r > budget).sum()), "frac_exceed": float((r > budget).mean()),
        }

    stats = {
        "u_hyem": _radius_stats(u_hyem, args.radius_budget),
        "u_noR": _radius_stats(u_noR, args.radius_budget),
        "lambda_text": float(args.lambda_text),
        "dim": int(args.dim),
        "geometry": str(args.geometry),
        "seed": int(args.seed),
        "train_seed": int(train_seed),
        "edge_holdout": args.edge_holdout,
        "n_edges_train": int(edges.shape[0]),
        "n_edges_total": int(edges_all.shape[0]),
    }
    with open(root / "radius_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    h = stats["u_hyem"]
    print(f"[radius] u_hyem  min={h['min']:.3f} mean={h['mean']:.3f} p95={h['p95']:.3f} "
          f"max={h['max']:.3f}  frac>R({args.radius_budget})={h['frac_exceed']:.4f}")

    print(f"[done] saved u_hyem.npy, u_noR.npy, z_euckg.npy under {root}")


if __name__ == "__main__":
    main()
