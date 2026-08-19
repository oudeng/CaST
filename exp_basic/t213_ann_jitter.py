#!/usr/bin/env python
"""Measure the ANN noise floor of the whole pipeline.

Discovered while validating T2.13: re-running a cell from a bit-for-bit
identical model (same u_hyem.npy / adapter_hyem.pt / gate_linear.pt, verified by
sha256) does NOT give bit-for-bit identical retrieval numbers. The reason is
`hnswlib.Index.add_items`, which is multithreaded and therefore builds a
slightly different proximity graph each time. Nothing else in the pipeline is
nondeterministic once the model is fixed.

That matters for T2.13 because the geometry contrast we are judging is on the
order of a few points, so we need to know the floor. This script rebuilds the
indexes R times from ONE frozen model and reports the spread of the headline
metrics. It is not a seed study -- the model is literally the same file.

Usage:
  python exp_basic/t213_ann_jitter.py --cell lorentz_hpo_inductive_d256_s0t0 \
      --dataset hpo --repeats 5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
MODEL_FILES = ["u_hyem.npy", "u_noR.npy", "z_euckg.npy", "adapter_hyem.pt",
               "adapter_noR.pt", "adapter_euckg.pt", "gate_linear.pt", "emb_nodes.npy"]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gproto_root", default="data_R1/gproto")
    ap.add_argument("--cell", default="lorentz_hpo_inductive_d256_s0t0")
    ap.add_argument("--dataset", default="hpo")
    ap.add_argument("--sub", default="5000_seed0")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--restrict_to_train", action="store_true", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--work", default="data_R1/gproto/_jitter")
    ap.add_argument("--out", default="../reports/phase2/t213_ann_jitter.csv")
    args = ap.parse_args()

    src = REPO / args.gproto_root / args.cell / args.dataset / args.sub
    if not src.exists():
        raise SystemExit(f"missing {src}")
    restrict = args.restrict_to_train
    if restrict is None:
        restrict = "inductive" in args.cell

    ref_hashes = {f: sha(src / f) for f in MODEL_FILES if (src / f).exists()}
    work = REPO / args.work
    rows = []
    for r in range(args.repeats):
        cfg = work / f"rep{r}"
        run = cfg / args.dataset / args.sub
        if run.exists():
            shutil.rmtree(run)
        run.mkdir(parents=True)
        for f in src.iterdir():
            if f.is_file():
                shutil.copy2(f, run / f.name)
        assert {f: sha(run / f) for f in ref_hashes} == ref_hashes, "model copy diverged"
        shutil.rmtree(run / "indexes", ignore_errors=True)

        cmd07 = [sys.executable, "scripts/07_build_indexes.py", "--dataset", args.dataset,
                 "--subset_size", args.sub.split("_")[0], "--seed", args.sub.split("seed")[1],
                 "--data_dir", str(cfg.relative_to(REPO))]
        if restrict:
            cmd07.append("--restrict_to_train")
        subprocess.run(cmd07, cwd=REPO, check=True, capture_output=True)
        subprocess.run([sys.executable, "scripts/12_rescore_R1.py", "--dataset", args.dataset,
                        "--subset_size", args.sub.split("_")[0],
                        "--seed", args.sub.split("seed")[1],
                        "--data_dir", str(cfg.relative_to(REPO)),
                        "--out_dir", str(cfg.relative_to(REPO)),
                        "--device", args.device, "--skip_cache"],
                       cwd=REPO, check=True, capture_output=True)

        for method in ("hyem_soft", "hyem_no_gate", "euclid_text"):
            df = pd.read_csv(run / "results" / f"per_query_{method}.csv")
            qh = df[df["type"] == "QH"]
            rows.append({"repeat": r, "method": method,
                         "QH_parent_hits10": float(qh["hits10"].mean()),
                         "QH_parent_mrr": float(qh["rr"].mean()),
                         "index_sha": sha(run / "indexes" / "index_hyem.bin")})
        print(f"  rep{r} done")

    df = pd.DataFrame(rows)
    agg = (df.groupby("method")[["QH_parent_hits10", "QH_parent_mrr"]]
             .agg(["mean", "std", "min", "max"]).reset_index())
    agg.columns = ["_".join(c).strip("_") for c in agg.columns]
    agg["n_repeats"] = args.repeats
    agg["cell"] = args.cell
    agg["n_distinct_indexes"] = df.groupby("method")["index_sha"].nunique().values
    Path(REPO / args.out).parent.mkdir(parents=True, exist_ok=True)
    agg.to_csv(REPO / args.out, index=False)
    print(agg.to_string(index=False))
    print(f"\nmodel files identical across all repeats: {json.dumps(ref_hashes, indent=2)}")
    print(f"wrote {REPO/args.out}")
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
