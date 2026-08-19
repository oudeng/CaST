#!/usr/bin/env python
"""T2.19 -- machine-check the alignment checklist across the three families.

An unaligned control is worse than no control, so every claim in the checklist
that CAN be reduced to "the two arms hold the same bytes" is reduced to that
here. Emits reports/phase2/t219_alignment_check.json.

Checks, per (dataset, protocol, dim, seed):
  A  inputs (01-03)              emb_nodes / queries_test / node_ids / splits
  B  edge set                    edges.csv, edges_train.csv, edge_holdout.json
  C  shared arms are the SAME    u_noR, z_euckg, gate_linear, adapter_euckg
                                 -- so the TransE-style comparison arm is one
                                    object, not three re-trainings
  D  the swap really happened    u_margin (rwalk cell) == u_hyem (margin_euclid
                                 cell), and u_hyem (rwalk cell) == u_rwalk
  E  index / retrieval settings   index_config.json, train_adapter_config.json
  F  euclid_kg per-query results  identical across families up to HNSW jitter
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ROOT = Path("data_R1/rwalk")
OUT = Path("../reports/phase2/t219_alignment_check.json")
NAME_RE = re.compile(r"^(margin_lorentz|margin_euclid|rwalk|rwalkraw|rwalkdir)_(hpo|do)_(full|holdout|inductive)_d(\d+)_s(\d+)t(\d+)$")
FAMILIES = ["margin_lorentz", "margin_euclid", "rwalk"]


def md5(p: Path) -> str:
    if not p.exists():
        return "MISSING"
    h = hashlib.md5()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main() -> None:
    cells = {}
    for p in sorted(ROOT.iterdir()):
        m = NAME_RE.match(p.name) if p.is_dir() else None
        if not m or not (p / "timing.json").exists():
            continue
        fam, ds, proto, dim, s, t = m.groups()
        cells[(fam, ds, proto, int(dim), int(s))] = p / ds / f"5000_seed{s}"

    keys = sorted({k[1:] for k in cells if k[0] in FAMILIES})
    # Two scopes. `all` = every family must hold the same bytes. `euclid` = only
    # the two arms whose downstream distance is ||.||_2 (margin_euclid and
    # rwalk); u_noR and train_adapter_config.json legitimately differ between
    # the hyperbolic and the Euclidean arm, because they RECORD the geometry.
    files = {
        "A_inputs": (["emb_nodes.npy", "queries_test.jsonl", "node_ids.txt",
                      "splits.json", "emb_queries_test.npy"], "all"),
        "B_edges": (["edges.csv", "edges_train.csv", "edge_holdout.json"], "all"),
        "C_shared_arms": (["z_euckg.npy", "gate_linear.pt", "adapter_euckg.pt"], "all"),
        "C2_euclid_arms": (["u_noR.npy", "train_adapter_config.json"], "euclid"),
        "E_settings": (["indexes/index_config.json"], "all"),
    }
    groups = list(files)
    results = defaultdict(lambda: {"match": 0, "mismatch": 0, "absent_everywhere": 0,
                                   "failures": []})

    for key in keys:
        all_present = [f for f in FAMILIES if (f,) + key in cells]
        if len(all_present) < 2:
            continue
        for grp in groups:
            fns, scope = files[grp]
            present = all_present if scope == "all" else [
                f for f in all_present if f in ("margin_euclid", "rwalk")]
            if len(present) < 2:
                continue
            for fn in fns:
                hs = {f: md5(cells[(f,) + key] / fn) for f in present}
                vals = set(hs.values())
                if vals == {"MISSING"}:
                    results[grp]["absent_everywhere"] += 1
                elif len(vals) == 1:
                    results[grp]["match"] += 1
                else:
                    results[grp]["mismatch"] += 1
                    results[grp]["failures"].append({"cell": list(key), "file": fn, "md5": hs})

    # ---- D: the swap really happened ---------------------------------------
    d = {"match": 0, "mismatch": 0, "failures": []}
    for key in keys:
        if ("rwalk",) + key not in cells or ("margin_euclid",) + key not in cells:
            continue
        a = md5(cells[("rwalk",) + key] / "u_margin.npy")
        b = md5(cells[("margin_euclid",) + key] / "u_hyem.npy")
        c = md5(cells[("rwalk",) + key] / "u_hyem.npy")
        e = md5(cells[("rwalk",) + key] / "u_rwalk.npy")
        ok = (a == b != "MISSING") and (c == e != "MISSING") and (a != c)
        (d.__setitem__("match", d["match"] + 1) if ok
         else (d["failures"].append({"cell": list(key), "u_margin": a, "twin_u_hyem": b,
                                     "rwalk_u_hyem": c, "u_rwalk": e}),
               d.__setitem__("mismatch", d["mismatch"] + 1)))
    results["D_swap"] = d

    # ---- F: the euclid_kg arm evaluates identically across families --------
    f_res = {"identical": 0, "n_cells": 0, "max_hits10_gap": 0.0, "max_mrr_gap": 0.0}
    for key in keys:
        present = [f for f in FAMILIES if (f,) + key in cells]
        if len(present) < 2:
            continue
        dfs = {}
        for f in present:
            p = cells[(f,) + key] / "results" / "per_query_euclid_kg.csv"
            if p.exists():
                dfs[f] = pd.read_csv(p).sort_values("qid")
        if len(dfs) < 2:
            continue
        f_res["n_cells"] += 1
        ref = dfs[present[0]]
        same = True
        for f in present[1:]:
            g = dfs[f]
            for col in ("hits10", "rr"):
                gap = float(np.abs(ref[col].to_numpy() - g[col].to_numpy()).mean())
                key_name = "max_hits10_gap" if col == "hits10" else "max_mrr_gap"
                f_res[key_name] = max(f_res[key_name], gap)
                if gap > 0:
                    same = False
        f_res["identical"] += int(same)
    results["F_euckg_eval"] = f_res

    out = {k: (dict(v) if not isinstance(v, dict) else v) for k, v in results.items()}
    out["_meta"] = {"n_cell_keys": len(keys), "families": FAMILIES,
                    "note": "keys are (dataset, protocol, dim, subset_seed)"}
    Path(OUT.parent).mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for k, v in out.items():
        if k == "_meta":
            continue
        print(k, {kk: vv for kk, vv in v.items() if kk != "failures"})
        for fail in v.get("failures", [])[:5]:
            print("   FAIL", fail)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
