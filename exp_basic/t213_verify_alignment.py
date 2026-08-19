#!/usr/bin/env python
"""T2.13 correctness gate: are the two geometry arms actually comparable?

The control is only meaningful if the Euclidean twin was denied exactly the
same supervision as the hyperbolic arm. Three things have to match, and none of
them is guaranteed by the runner alone -- they are checked here, after the fact,
by hashing the artifacts:

  1. the DATA           edges.csv, splits.json, node2idx.json, node_ids.txt,
                        emb_nodes.npy, queries_test.jsonl, query_ids_test.txt
                        (shared 01-03 base, hard-linked into every cell)
  2. the HELD-OUT EDGES  edge_holdout.json, edges_heldout.csv, edges_train.csv
                        (written by 04_train_embeddings.py; a function of the
                        data only, but recomputed independently in every run)
  3. the INDUCTIVE NODE SET  index_allowed_nodes.npy
                        (written by 07_build_indexes.py)

Comparisons made:
  A. lorentz vs euclidean, within every (dataset, protocol, dim, seed) cell
  B. across dim, within (dataset, protocol, geometry, seed) -- the holdout must
     not depend on d
  C. gproto lorentz vs the T2.2 `data_R1/memtest` runs -- proves T2.13 reuses
     the SAME held-out edge set T2.2 used, not merely a self-consistent one

Exit code 1 if any comparison fails.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

GP_RE = re.compile(r"^(lorentz|euclidean)_(hpo|do)_(full|holdout|inductive)_d(\d+)_s(\d+)t(\d+)$")
MT_RE = re.compile(r"^(hpo|do)_(full|holdout|inductive)_d(\d+)$")

DATA_FILES = ["edges.csv", "splits.json", "node2idx.json", "node_ids.txt",
              "emb_nodes.npy", "queries_test.jsonl", "query_ids_test.txt",
              "emb_queries_test.npy", "emb_queries_train.npy"]
HOLDOUT_FILES = ["edge_holdout.json", "edges_heldout.csv", "edges_train.csv"]
INDEX_FILES = ["index_allowed_nodes.npy"]
ALL_FILES = DATA_FILES + HOLDOUT_FILES + INDEX_FILES


def sha(p: Path) -> str | None:
    if not p.exists():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def fingerprint(run: Path) -> dict:
    return {f: sha(run / f) for f in ALL_FILES}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gproto_root", default="data_R1/gproto")
    ap.add_argument("--memtest_root", default="data_R1/memtest")
    ap.add_argument("--out", default="../reports/phase2/t213_alignment_check.json")
    args = ap.parse_args()

    gp = Path(args.gproto_root)
    fp: dict[tuple, dict] = {}
    for d in sorted(gp.iterdir()):
        m = GP_RE.match(d.name)
        if not m or not (d / "timing.json").exists():
            continue
        geom, ds, proto, dim, ss, ts = m.groups()
        run = d / ds / f"5000_seed{ss}"
        fp[(ds, proto, int(dim), int(ss), int(ts), geom)] = fingerprint(run)

    failures, checks = [], []

    # ---- A. lorentz vs euclidean inside every cell --------------------------
    cells = sorted({k[:5] for k in fp})
    n_a = 0
    for c in cells:
        a, b = fp.get((*c, "lorentz")), fp.get((*c, "euclidean"))
        if a is None or b is None:
            continue
        n_a += 1
        for f in ALL_FILES:
            if a[f] != b[f]:
                failures.append({"check": "A_geometry_arms", "cell": list(c), "file": f,
                                 "lorentz": a[f], "euclidean": b[f]})
    checks.append({"check": "A_geometry_arms",
                   "desc": "lorentz vs euclidean-twin share edges/splits/holdout/index-allowed",
                   "n_cells": n_a, "n_files_each": len(ALL_FILES),
                   "n_comparisons": n_a * len(ALL_FILES),
                   "n_failures": sum(1 for x in failures if x["check"] == "A_geometry_arms")})

    # ---- B. the holdout must not depend on d --------------------------------
    by_nodim = defaultdict(list)
    for (ds, proto, dim, ss, ts, geom), v in fp.items():
        by_nodim[(ds, proto, ss, ts, geom)].append((dim, v))
    n_b = 0
    nf0 = len(failures)
    for key, lst in sorted(by_nodim.items()):
        lst.sort()
        ref_dim, ref = lst[0]
        for dim, v in lst[1:]:
            n_b += 1
            for f in HOLDOUT_FILES + DATA_FILES + INDEX_FILES:
                if ref[f] != v[f]:
                    failures.append({"check": "B_dim_invariance", "cell": list(key),
                                     "file": f, "dim_ref": ref_dim, "dim": dim})
    checks.append({"check": "B_dim_invariance",
                   "desc": "held-out edge set and inductive node set do not depend on d",
                   "n_comparisons": n_b, "n_failures": len(failures) - nf0})

    # ---- C. gproto lorentz vs the T2.2 memtest runs -------------------------
    mt = Path(args.memtest_root)
    n_c = 0
    nf0 = len(failures)
    matched = []
    for d in sorted(mt.iterdir()) if mt.exists() else []:
        m = MT_RE.match(d.name)
        if not m or not (d / "timing.json").exists():
            continue
        ds, proto, dim = m.groups()
        run = d / ds / "5000_seed0"
        ref = fp.get((ds, proto, int(dim), 0, 0, "lorentz"))
        if ref is None:
            continue
        v = fingerprint(run)
        n_c += 1
        matched.append(f"{ds}_{proto}_d{dim}")
        for f in ALL_FILES:
            if ref[f] != v[f]:
                failures.append({"check": "C_vs_T22", "cell": [ds, proto, dim], "file": f,
                                 "gproto": ref[f], "memtest": v[f]})
    checks.append({"check": "C_vs_T22",
                   "desc": "T2.13 reuses the SAME held-out edges / inductive nodes as T2.2",
                   "n_cells": n_c, "matched": matched,
                   "n_failures": len(failures) - nf0})

    # ---- manifest contents, for the report ----------------------------------
    manifests = {}
    for (ds, proto, dim, ss, ts, geom), _ in sorted(fp.items()):
        if geom != "lorentz" or dim != 256 or ts != 0:
            continue
        p = gp / f"{geom}_{ds}_{proto}_d{dim}_s{ss}t{ts}" / ds / f"5000_seed{ss}" / "edge_holdout.json"
        if p.exists():
            manifests[f"{ds}_{proto}_s{ss}"] = json.loads(p.read_text())

    ok = not failures
    out = {"ok": ok, "n_cells_fingerprinted": len(fp), "checks": checks,
           "failures": failures[:50], "n_failures_total": len(failures),
           "edge_holdout_manifests": manifests}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))

    for c in checks:
        print(f"  [{'PASS' if c['n_failures'] == 0 else 'FAIL'}] {c['check']:20s} "
              f"comparisons={c.get('n_comparisons', c.get('n_cells'))} failures={c['n_failures']}")
    print(f"\nfingerprinted {len(fp)} cells -> {args.out}")
    if not ok:
        print(json.dumps(failures[:10], indent=2))
        sys.exit(1)
    print("ALIGNMENT OK: both geometry arms saw identical data, identical held-out "
          "edges and identical inductive node sets; and these match T2.2.")


if __name__ == "__main__":
    main()
