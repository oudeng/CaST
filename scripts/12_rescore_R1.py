#!/usr/bin/env python
"""Re-score a finished run: rich per-query records + a pooled-candidate cache.

Reads a run directory (which may be the frozen R0 data/processed -- it is only
ever opened for reading) and writes everything to a separate --out_dir.

Two outputs per run:

  results/per_query_<method>.csv
      One row per query with rr / hits@1,5,10 / nDCG@10 and, for Q-H, ancestor
      precision/recall/F1. R0 stored only `rr`, which is enough for Hits@k but
      not for Ancestor F1, and per-query values are what the stratified tables
      and paired tests in T1.3-T1.6 need.

  cache/candidates_test.npz
      The pooled candidate set C_E ∪ C_H per query with both score vectors and
      per-source membership masks, so the alpha sweep, the four normalization
      schemes, the gate-flip experiment and the 3x3 ablation can all re-rank
      without touching the ANN indexes again.

No retraining: model weights, embeddings and indexes are loaded as they are.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from hyem.eval.candidates import build_cache
from hyem.eval.metrics import per_query_record
from hyem.eval.run_eval import evaluate_method
from hyem.indexing.hnsw import load_hnsw
from hyem.io import read_jsonl, load_npy, save_csv
from hyem.models.adapter import build_adapter
from hyem.models.gate import LinearGate, predict_gate
from hyem.retrieval.retriever import RetrievalConfig
from hyem.utils import ensure_dir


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


def load_run(root: Path, device: str):
    with open(root / "node_ids.txt", "r", encoding="utf-8") as f:
        node_ids = [line.strip() for line in f if line.strip()]

    e_nodes = np.load(root / "emb_nodes.npy").astype(np.float32)
    u_hyem = np.load(root / "u_hyem.npy").astype(np.float32)
    u_noR = np.load(root / "u_noR.npy").astype(np.float32)
    z_euckg = np.load(root / "z_euckg.npy").astype(np.float32)

    idx = root / "indexes"
    idx_E = load_hnsw(idx / "index_text.bin", dim=e_nodes.shape[1], space="cosine", ef_search=100)
    idx_H = load_hnsw(idx / "index_hyem.bin", dim=u_hyem.shape[1], space="l2", ef_search=100)
    idx_H2 = load_hnsw(idx / "index_noR.bin", dim=u_noR.shape[1], space="l2", ef_search=100)
    idx_Z = load_hnsw(idx / "index_euckg.bin", dim=z_euckg.shape[1], space="l2", ef_search=100)

    # The adapter architecture is a property of the run, not a constant: since
    # T1.7 exposes --adapter_type, hard-coding LinearAdapter here would fail to
    # load an MLP checkpoint. 05_train_adapters.py always writes the config it
    # used, so read it back; missing file => an R0-era run => linear.
    acfg_path = root / "train_adapter_config.json"
    acfg = json.loads(acfg_path.read_text(encoding="utf-8")) if acfg_path.exists() else {}
    a_type = str(acfg.get("adapter_type", "linear"))
    a_hidden = int(acfg.get("mlp_hidden_dim", 128))
    a_dropout = float(acfg.get("mlp_dropout", 0.0))

    def _adapter(path, out_dim):
        a = build_adapter(a_type, e_nodes.shape[1], out_dim,
                          hidden_dim=a_hidden, dropout=a_dropout).to(device)
        a.load_state_dict(torch.load(path, map_location=device))
        a.eval()
        return a

    ad_hyem = _adapter(root / "adapter_hyem.pt", u_hyem.shape[1])
    ad_noR = _adapter(root / "adapter_noR.pt", u_noR.shape[1])
    ad_euc = _adapter(root / "adapter_euckg.pt", z_euckg.shape[1])

    return dict(
        node_ids=node_ids, e_nodes=e_nodes, u_hyem=u_hyem, u_noR=u_noR, z_euckg=z_euckg,
        idx_E=idx_E, idx_H=idx_H, idx_H2=idx_H2, idx_Z=idx_Z,
        ad_hyem=ad_hyem, ad_noR=ad_noR, ad_euc=ad_euc,
    )


def _run_geometry(root: Path) -> str:
    """Geometry the run was trained with: adapter config first, then embeddings.

    Both trainers serialize their whole config, so this is a read-back rather
    than a re-declaration. If the two disagree the run is internally
    inconsistent (adapter scored with a different distance than the coordinates
    were trained with) and evaluating it would be meaningless, so it is fatal.
    """
    g = []
    p = root / "train_adapter_config.json"
    if p.exists():
        g.append(str(json.loads(p.read_text(encoding="utf-8")).get("geometry", "lorentz")))
    p = root / "train_embeddings_config.json"
    if p.exists():
        g.append(str(json.loads(p.read_text(encoding="utf-8")).get("base", {}).get("geometry", "lorentz")))
    if len(set(g)) > 1:
        raise SystemExit(f"inconsistent geometry across configs in {root}: {g}")
    return g[0] if g else "lorentz"


def gate_scores_for(root: Path, items: list, dim: int, device: str):
    p = root / "gate_linear.pt"
    if not p.exists():
        return None
    gate = LinearGate(in_dim=dim).to(device)
    gate.load_state_dict(torch.load(p, map_location=device))
    X = np.stack([it["e_q"] for it in items], axis=0).astype(np.float32)
    s = predict_gate(gate, X, device=device)
    return {it["qid"]: float(v) for it, v in zip(items, s)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["hpo", "do", "go", "mesh"])
    ap.add_argument("--subset_size", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data_dir", default="data/processed", help="run directory to READ")
    ap.add_argument("--out_dir", required=True, help="directory to WRITE (never data/processed)")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--L_h", type=int, default=200)
    ap.add_argument("--L_e", type=int, default=200)
    ap.add_argument("--anc_k", type=int, default=50)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip_cache", action="store_true")
    args = ap.parse_args()

    sub = f"{args.subset_size}_seed{args.seed}"
    root = Path(args.data_dir) / args.dataset / sub
    out = Path(args.out_dir) / args.dataset / sub

    if Path(args.out_dir).resolve() == Path("data/processed").resolve():
        raise SystemExit("refusing to write into the frozen R0 directory data/processed")

    ensure_dir(out / "results")
    ensure_dir(out / "cache")

    print(f"[read ] {root}")
    print(f"[write] {out}")

    A = load_run(root, args.device)
    items = attach_embeddings(root, "test")
    gs = gate_scores_for(root, items, A["e_nodes"].shape[1], args.device)
    # R1 task T2.1: which distance the u_* arms are scored with is a property of
    # the run, exactly like adapter_type above. Read it back from the configs the
    # trainers wrote; an R0-era run has no such key => lorentz.
    geometry = _run_geometry(root)
    if geometry != "lorentz":
        print(f"[geometry] this run is the {geometry} twin; u_* arms rerank with ||u_q-u_v||_2")
    cfg = RetrievalConfig(k=args.k, L_h=args.L_h, L_e=args.L_e, anc_k=args.anc_k,
                          geometry=geometry, device=args.device)

    methods = {
        "euclid_text": dict(u_nodes=None, z_nodes=None, idx_H=A["idx_H"], idx_Z=A["idx_Z"],
                            adapter_hyp=None, adapter_euc=None, gate_scores=None),
        "euclid_kg": dict(u_nodes=None, z_nodes=A["z_euckg"], idx_H=A["idx_H"], idx_Z=A["idx_Z"],
                          adapter_hyp=None, adapter_euc=A["ad_euc"], gate_scores=None),
        "hyp_noR": dict(u_nodes=A["u_noR"], z_nodes=None, idx_H=A["idx_H2"], idx_Z=A["idx_Z"],
                        adapter_hyp=A["ad_noR"], adapter_euc=None, gate_scores=None),
        "hyem_no_gate": dict(u_nodes=A["u_hyem"], z_nodes=None, idx_H=A["idx_H"], idx_Z=A["idx_Z"],
                             adapter_hyp=A["ad_hyem"], adapter_euc=None, gate_scores=None),
        "hyem_hard": dict(u_nodes=A["u_hyem"], z_nodes=A["z_euckg"], idx_H=A["idx_H"], idx_Z=A["idx_Z"],
                          adapter_hyp=A["ad_hyem"], adapter_euc=A["ad_euc"], gate_scores=gs),
        "hyem_soft": dict(u_nodes=A["u_hyem"], z_nodes=A["z_euckg"], idx_H=A["idx_H"], idx_Z=A["idx_Z"],
                          adapter_hyp=A["ad_hyem"], adapter_euc=A["ad_euc"], gate_scores=gs),
    }

    # Rich per-query records need the ranked lists, which evaluate_method does
    # not return, so recompute them through the same retrieval entry points.
    from hyem.eval.run_eval import evaluate_method as _eval

    summary_rows = []
    for mname, kw in methods.items():
        print(f"  == {mname}")
        per_df, summary = _eval(
            queries=items, method_name=mname, node_ids=A["node_ids"], e_nodes=A["e_nodes"],
            u_nodes=kw["u_nodes"], z_nodes=kw["z_nodes"], idx_E=A["idx_E"],
            idx_H=kw["idx_H"], idx_Z=kw["idx_Z"],
            adapter_hyp=kw["adapter_hyp"], adapter_euc=kw["adapter_euc"],
            gate_scores=kw["gate_scores"], cfg=cfg,
        )
        # augment: hits@k derivable from rr; ancestor F1 needs a second pass
        rich = _rich_records(items, mname, A, kw, cfg, args.device)
        rich_df = pd.DataFrame(rich)
        merged = per_df.merge(rich_df.drop(columns=["type"]), on="qid", how="left", suffixes=("", "_r"))
        if "rr_r" in merged.columns:
            drift = (merged["rr"] - merged["rr_r"]).abs().max()
            if drift > 1e-9:
                print(f"     WARNING: rr drift {drift:.2e} between passes")
            merged = merged.drop(columns=["rr_r"])
        merged.to_csv(out / "results" / f"per_query_{mname}.csv", index=False)
        summary_rows.append({"method": mname, **summary})

    save_csv(pd.DataFrame(summary_rows), out / "results" / "summary.csv")
    print(pd.DataFrame(summary_rows).to_string(index=False))

    if not args.skip_cache:
        print("  == building candidate cache")
        cache = build_cache(
            queries=items, node_ids=A["node_ids"], e_nodes=A["e_nodes"], u_nodes=A["u_hyem"],
            idx_E=A["idx_E"], idx_H=A["idx_H"], adapter_hyp=A["ad_hyem"],
            L_e=args.L_e, L_h=args.L_h, geometry=geometry,
            meta={"dataset": args.dataset, "subset_size": args.subset_size, "seed": args.seed,
                  "source_dir": str(root), "dim_text": int(A["e_nodes"].shape[1]),
                  "dim_hyp": int(A["u_hyem"].shape[1]), "geometry": geometry},
        )
        cache.save(out / "cache" / "candidates_test.npz")
        sizes = np.diff(cache.offsets)
        print(f"     {len(cache)} queries, pool size mean={sizes.mean():.1f} "
              f"min={sizes.min()} max={sizes.max()}")

    # gold sets, for pool-recall and stratification downstream
    gold = {it["qid"]: {"pos": list(it.get("pos_ids") or []),
                        "anc": list(it.get("anc_ids") or []),
                        "type": it["type"],
                        "focus": it.get("focus_id")} for it in items}
    (out / "cache" / "gold_test.json").write_text(json.dumps(gold), encoding="utf-8")
    if gs:
        (out / "cache" / "gate_scores_test.json").write_text(json.dumps(gs), encoding="utf-8")
    print(f"[done] {out}")


def _rich_records(items, mname, A, kw, cfg, device):
    """Second pass that keeps the ranked lists so ancestor F1 can be computed."""
    from hyem.retrieval.retriever import (
        retrieve_euclidean_text, retrieve_euclidean_kg, retrieve_hyem_hyperbolic,
        retrieve_hard_route, retrieve_soft_mix,
    )
    out = []
    for q in items:
        e_q, qid, qt = q["e_q"], q["qid"], q["type"]
        focus = q.get("focus_id")
        exclude = {focus} if focus else None
        gs = kw["gate_scores"]
        a = float(gs.get(qid, 1.0)) if gs else 1.0

        if mname == "euclid_text":
            r = retrieve_euclidean_text(e_q, A["e_nodes"], A["idx_E"], A["node_ids"], cfg, exclude=exclude)
        elif mname == "euclid_kg":
            r = retrieve_euclidean_kg(e_q, A["ad_euc"], A["z_euckg"], A["idx_Z"], A["node_ids"], cfg, exclude=exclude)
        elif mname == "hyp_noR":
            r = retrieve_hyem_hyperbolic(e_q, A["ad_noR"], A["u_noR"], A["idx_H2"], A["node_ids"], cfg, exclude=exclude)
        elif mname == "hyem_no_gate":
            r = retrieve_hyem_hyperbolic(e_q, A["ad_hyem"], A["u_hyem"], A["idx_H"], A["node_ids"], cfg, exclude=exclude)
        elif mname == "hyem_hard":
            r = retrieve_hard_route(e_q=e_q, adapter_hyp=A["ad_hyem"], adapter_euc=A["ad_euc"], gate_score=a,
                                    e_nodes=A["e_nodes"], u_nodes=A["u_hyem"], z_nodes=A["z_euckg"],
                                    idx_E=A["idx_E"], idx_H=A["idx_H"], idx_Z=A["idx_Z"],
                                    node_ids=A["node_ids"], cfg=cfg, exclude=exclude)
        elif mname == "hyem_soft":
            r = retrieve_soft_mix(text=q.get("text", ""), e_q=e_q, adapter_hyp=A["ad_hyem"], gate_score=a,
                                  e_nodes=A["e_nodes"], u_nodes=A["u_hyem"], idx_E=A["idx_E"], idx_H=A["idx_H"],
                                  node_ids=A["node_ids"], cfg=cfg, exclude=exclude)
        else:
            raise ValueError(mname)

        gt = set(q["pos_ids"])
        anc = set(q.get("anc_ids", [])) if qt == "QH" else None
        out.append(per_query_record(qid, qt, r, gt, anc=anc, anc_k=cfg.anc_k))
    return out


if __name__ == "__main__":
    main()
