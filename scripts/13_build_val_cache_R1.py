#!/usr/bin/env python
"""Build a pooled-candidate cache for the *validation* split (T1.5a).

The four score-alignment schemes include `temp`, whose two temperatures must be
selected on data that is not the test set. R0 never cached anything for val, so
this script runs the same ANN pass as scripts/12_rescore_R1.py but on
queries_val.jsonl, and writes the result under data_R1/alpha/ (never into the
frozen data/processed).

No retraining: adapters, embeddings and HNSW indexes are loaded as they are.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hyem.eval.candidates import build_cache
from hyem.indexing.hnsw import load_hnsw
from hyem.io import read_jsonl, load_npy
from hyem.models.adapter import LinearAdapter
from hyem.models.gate import LinearGate, predict_gate
from hyem.utils import ensure_dir

FROZEN = Path("data/processed").resolve()


def attach_embeddings(root: Path, split: str) -> list:
    items = read_jsonl(root / f"queries_{split}.jsonl")
    X = load_npy(root / f"emb_queries_{split}.npy")
    with open(root / f"query_ids_{split}.txt", "r", encoding="utf-8") as f:
        qids = [line.strip() for line in f if line.strip()]
    assert len(items) == X.shape[0] == len(qids)
    for it, qid, x in zip(items, qids, X):
        it["qid"] = qid
        it["e_q"] = x
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["hpo", "do", "go", "mesh"])
    ap.add_argument("--subset_size", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="val")
    ap.add_argument("--data_dir", default="data/processed", help="run directory to READ")
    ap.add_argument("--out_dir", default="data_R1/alpha/valcache")
    ap.add_argument("--L_h", type=int, default=200)
    ap.add_argument("--L_e", type=int, default=200)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    out_root = Path(args.out_dir).resolve()
    if out_root == FROZEN or FROZEN in out_root.parents:
        raise SystemExit("refusing to write into the frozen R0 directory data/processed")

    sub = f"{args.subset_size}_seed{args.seed}"
    root = Path(args.data_dir) / args.dataset / sub
    out = Path(args.out_dir) / args.dataset / sub
    ensure_dir(out)

    print(f"[read ] {root}")
    print(f"[write] {out}")

    with open(root / "node_ids.txt", "r", encoding="utf-8") as f:
        node_ids = [line.strip() for line in f if line.strip()]
    e_nodes = np.load(root / "emb_nodes.npy").astype(np.float32)
    u_hyem = np.load(root / "u_hyem.npy").astype(np.float32)

    idx_E = load_hnsw(root / "indexes" / "index_text.bin", dim=e_nodes.shape[1],
                      space="cosine", ef_search=100)
    idx_H = load_hnsw(root / "indexes" / "index_hyem.bin", dim=u_hyem.shape[1],
                      space="l2", ef_search=100)

    ad = LinearAdapter(e_nodes.shape[1], u_hyem.shape[1]).to(args.device)
    ad.load_state_dict(torch.load(root / "adapter_hyem.pt", map_location=args.device))
    ad.eval()

    items = attach_embeddings(root, args.split)
    cache = build_cache(
        queries=items, node_ids=node_ids, e_nodes=e_nodes, u_nodes=u_hyem,
        idx_E=idx_E, idx_H=idx_H, adapter_hyp=ad, L_e=args.L_e, L_h=args.L_h,
        meta={"dataset": args.dataset, "subset_size": args.subset_size, "seed": args.seed,
              "split": args.split, "source_dir": str(root),
              "dim_text": int(e_nodes.shape[1]), "dim_hyp": int(u_hyem.shape[1])},
    )
    cache.save(out / f"candidates_{args.split}.npz")

    gold = {it["qid"]: {"pos": list(it.get("pos_ids") or []),
                        "anc": list(it.get("anc_ids") or []),
                        "type": it["type"],
                        "focus": it.get("focus_id")} for it in items}
    (out / f"gold_{args.split}.json").write_text(json.dumps(gold), encoding="utf-8")

    gp = root / "gate_linear.pt"
    if gp.exists():
        gate = LinearGate(in_dim=e_nodes.shape[1]).to(args.device)
        gate.load_state_dict(torch.load(gp, map_location=args.device))
        X = np.stack([it["e_q"] for it in items], axis=0).astype(np.float32)
        s = predict_gate(gate, X, device=args.device)
        (out / f"gate_scores_{args.split}.json").write_text(
            json.dumps({it["qid"]: float(v) for it, v in zip(items, s)}), encoding="utf-8")

    sizes = np.diff(cache.offsets)
    print(f"[done] {len(cache)} queries, pool size mean={sizes.mean():.1f} "
          f"min={sizes.min()} max={sizes.max()}")


if __name__ == "__main__":
    main()
