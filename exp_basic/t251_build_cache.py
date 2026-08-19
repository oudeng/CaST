#!/usr/bin/env python
"""T2.5.1 -- pooled-candidate cache for the Q-H val and test queries of a cell.

The full-scale matrix (T2.15 / T2.24) was run with `--skip_cache`, so the only
thing on disk is the *finished* ranking of six fixed methods. Stratum-aware
routing needs one more degree of freedom: an arbitrary PER-QUERY mixing weight
alpha, because

    hard routing  = alpha_i in {0, gate_i}          (text index / QuAM soft)
    soft routing  = alpha_i = gate_i * p_i          (p = router probability)

and the val split has no stored rankings at all, yet k and the threshold must be
chosen on val. Caching C = C_E u C_H with both score vectors once per cell makes
every one of those a numpy re-ranking of the same pool, so all five systems are
produced by the same code path on identical queries.

Reads (never writes) data_R1/fullscale and data_R1/go.
Writes data_R1/routing/cache/<cell>_<split>.npz.

The cache is bit-identical in construction to `hyem.eval.candidates.build_cache`
(that function is called directly); only the query subset differs (Q-H only,
plus the val split).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t251_common import (DATASETS, DIMS, GEOMETRY, PROTOCOLS, REPO, ROUT, SEEDS,
                         cell_name, load_split, run_dir)

from hyem.eval.candidates import build_cache
from hyem.indexing.hnsw import load_hnsw
from hyem.models.adapter import build_adapter
from hyem.models.gate import LinearGate, predict_gate


def _adapter(run: Path, path: Path, in_dim: int, out_dim: int, device: str):
    acfg_path = run / "train_adapter_config.json"
    acfg = json.loads(acfg_path.read_text(encoding="utf-8")) if acfg_path.exists() else {}
    a = build_adapter(str(acfg.get("adapter_type", "linear")), in_dim, out_dim,
                      hidden_dim=int(acfg.get("mlp_hidden_dim", 128)),
                      dropout=float(acfg.get("mlp_dropout", 0.0))).to(device)
    a.load_state_dict(torch.load(path, map_location=device))
    a.eval()
    return a


def build_one(ds: str, proto: str, dim: int, seed: int, geom: str, device: str,
              splits=("val", "test"), force: bool = False) -> None:
    run = run_dir(ds, geom, proto, dim, seed)
    cell = cell_name(ds, geom, proto, dim, seed)
    if not (run / "u_hyem.npy").exists():
        print(f"[skip] {cell}: no u_hyem.npy")
        return

    todo = [s for s in splits
            if force or not (ROUT / "cache" / f"{cell}_{s}.npz").exists()]
    if not todo:
        print(f"[skip] {cell}: cached")
        return

    node_ids = [l.strip() for l in open(run / "node_ids.txt", encoding="utf-8") if l.strip()]
    e_nodes = np.load(run / "emb_nodes.npy").astype(np.float32)
    u_hyem = np.load(run / "u_hyem.npy").astype(np.float32)
    idx_E = load_hnsw(run / "indexes" / "index_text.bin", dim=e_nodes.shape[1],
                      space="cosine", ef_search=100)
    idx_H = load_hnsw(run / "indexes" / "index_hyem.bin", dim=u_hyem.shape[1],
                      space="l2", ef_search=100)
    ad = _adapter(run, run / "adapter_hyem.pt", e_nodes.shape[1], u_hyem.shape[1], device)

    gate = LinearGate(in_dim=e_nodes.shape[1]).to(device)
    gate.load_state_dict(torch.load(run / "gate_linear.pt", map_location=device))

    geometry = json.loads((run / "train_adapter_config.json").read_text(
        encoding="utf-8")).get("geometry", "lorentz")

    for split in todo:
        items = load_split(run, split)
        qh = [q for q in items if q["type"] == "QH"]
        t0 = time.time()
        cache = build_cache(
            queries=qh, node_ids=node_ids, e_nodes=e_nodes, u_nodes=u_hyem,
            idx_E=idx_E, idx_H=idx_H, adapter_hyp=ad, L_e=200, L_h=200,
            geometry=geometry,
            meta={"cell": cell, "dataset": ds, "protocol": proto, "dim": dim,
                  "seed": seed, "geometry": geometry, "split": split,
                  "source_dir": str(run)},
        )
        cache.save(ROUT / "cache" / f"{cell}_{split}.npz")

        # gate score + gold, so the aggregator never has to reopen the run tree
        X = np.stack([q["e_q"] for q in qh]).astype(np.float32)
        gs = predict_gate(gate, X, device=device)
        side = {q["qid"]: {"gate": float(g),
                           "pos": list(q.get("pos_ids") or []),
                           "anc": list(q.get("anc_ids") or []),
                           "focus": q.get("focus_id"),
                           "text": q.get("text", "")}
                for q, g in zip(qh, gs)}
        (ROUT / "cache" / f"{cell}_{split}_side.json").write_text(json.dumps(side))
        print(f"[ok  ] {cell} {split}: {len(qh)} Q-H, {time.time()-t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--protocols", nargs="*", default=PROTOCOLS)
    ap.add_argument("--dims", nargs="*", type=int, default=DIMS)
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--geometries", nargs="*", default=[GEOMETRY])
    ap.add_argument("--splits", nargs="*", default=["val", "test"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(1)
    (ROUT / "cache").mkdir(parents=True, exist_ok=True)
    for ds in args.datasets:
        for proto in args.protocols:
            for dim in args.dims:
                for seed in args.seeds:
                    for geom in args.geometries:
                        build_one(ds, proto, dim, seed, geom, args.device,
                                  tuple(args.splits), args.force)


if __name__ == "__main__":
    main()
