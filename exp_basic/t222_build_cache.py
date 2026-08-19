#!/usr/bin/env python
"""T2.22 step 1: build pooled-candidate caches for the four d=256 geometry cells.

The gate-flip experiment (T1.5c / T2.22) re-ranks a cached candidate pool; the
Block A' geometry-control cells under data_R1/geomctl/ ship results/ and
gate_scores but no candidates_test.npz, so build it here.

Nothing is retrained: embeddings, adapters, gates and HNSW indexes are read as
they are from data_R1/geomctl/<geom>_<ds>_dim256/<ds>/5000_seed0/ and the only
new artefact is cache/candidates_test.npz under data_R1/gflip256/.

Reuses hyem.eval.candidates.build_cache and the loaders of
scripts/12_rescore_R1.py verbatim.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from hyem.eval.candidates import build_cache

_R = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("_rescore", _R / "scripts" / "12_rescore_R1.py")
_rescore = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rescore)

GEOMS = ["lorentz", "euclidean"]
DATASETS = ["hpo", "do"]
SUB = "5000_seed0"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_root", default="data_R1/geomctl")
    ap.add_argument("--out_root", default="data_R1/gflip256")
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--L_e", type=int, default=200)
    ap.add_argument("--L_h", type=int, default=200)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    if "data/processed" in str(out_root.resolve()):
        raise SystemExit("refusing to write near the frozen R0 directory")

    for ds in DATASETS:
        for geom in GEOMS:
            cell = f"{geom}_{ds}_dim{args.dim}"
            root = Path(args.src_root) / cell / ds / SUB
            out = out_root / cell / ds / SUB / "cache"
            out.mkdir(parents=True, exist_ok=True)
            dst = out / "candidates_test.npz"
            if dst.exists():
                print(f"[skip ] {dst} exists")
                continue

            print(f"[read ] {root}")
            geometry = _rescore._run_geometry(root)
            assert geometry == geom, f"{root} declares geometry={geometry}, expected {geom}"

            A = _rescore.load_run(root, args.device)
            items = _rescore.attach_embeddings(root, "test")
            assert A["u_hyem"].shape[1] == args.dim, A["u_hyem"].shape

            cache = build_cache(
                queries=items, node_ids=A["node_ids"], e_nodes=A["e_nodes"],
                u_nodes=A["u_hyem"], idx_E=A["idx_E"], idx_H=A["idx_H"],
                adapter_hyp=A["ad_hyem"], L_e=args.L_e, L_h=args.L_h,
                geometry=geometry,
                meta={"dataset": ds, "subset_size": 5000, "seed": 0,
                      "source_dir": str(root), "cell": cell,
                      "dim_text": int(A["e_nodes"].shape[1]),
                      "dim_hyp": int(A["u_hyem"].shape[1]), "geometry": geometry},
            )
            cache.save(dst)
            sizes = np.diff(cache.offsets)
            print(f"[write] {dst}  n_q={len(cache)} pool mean={sizes.mean():.1f} "
                  f"min={sizes.min()} max={sizes.max()}")

            # gold + gate copied so the flip script reads one directory only
            for f in ("gold_test.json", "gate_scores_test.json"):
                src = root / "cache" / f
                (out / f).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    print("[done]")


if __name__ == "__main__":
    main()
