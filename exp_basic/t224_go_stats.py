#!/usr/bin/env python
"""T2.24 -- ontology statistics for GO, on the same footing as HPO and DO.

Computed straight from the three pinned .obo releases so the three columns are
produced by one code path. Two figures the repo does NOT already give us:

  * avg_branching over INTERNAL nodes only. `hyem.ontology.graph.compute_stats`
    divides the edge count by ALL nodes, leaves included, which understates
    branching by roughly the leaf fraction. Phase 0 recorded HPO 4.05 / DO 6.95
    on the internal-node convention, so that is the convention used here.
  * per-namespace breakdown for GO, which is a 3-root forest.

Output: reports/phase2/ontology_go.csv rows with section == "stats".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hyem.ontology.obo import build_edges, parse_obo
from hyem.ontology.graph import build_parent_child_maps, compute_min_depths, find_roots

PINNED = {
    "hpo": "data_R1/raw_pinned/hp.obo",
    "do": "data_R1/raw_pinned/doid.obo",
    "go": "data_R1/raw_pinned/go-basic.obo",
}


def file_digests(path: Path) -> dict:
    m, s = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            m.update(part)
            s.update(part)
    return {"md5": m.hexdigest(), "sha256": s.hexdigest()}


def read_header(path: Path) -> dict:
    out = {}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for _ in range(64):
            line = f.readline()
            if not line or line.startswith("[Term]"):
                break
            if line.startswith("data-version:"):
                out["data_version"] = line.split(":", 1)[1].strip()
            if line.startswith("format-version:"):
                out["format_version"] = line.split(":", 1)[1].strip()
    return out


def namespaces(path: Path) -> dict:
    """term id -> namespace. The repo's OBO parser drops the field."""
    ns, cur = {}, None
    for raw in open(path, "r", encoding="utf-8", errors="ignore"):
        line = raw.strip()
        if line == "[Term]":
            cur = None
        elif line.startswith("id:"):
            cur = line.split("id:", 1)[1].strip()
        elif line.startswith("namespace:") and cur:
            ns[cur] = line.split("namespace:", 1)[1].strip()
    return ns


def describe(ds: str, path: Path) -> tuple[dict, list]:
    terms, alt = parse_obo(path)
    edges = build_edges(terms, alt)
    parents, children = build_parent_child_maps(edges)
    nodes = set(terms)
    roots = find_roots(nodes, parents)
    depth = compute_min_depths(roots, children)

    dvals = np.array([depth[t] for t in nodes if t in depth])
    npar = np.array([len(parents.get(t, [])) for t in nodes])
    internal = [t for t in nodes if children.get(t)]
    branch_internal = np.array([len(children[t]) for t in internal])
    nchild_all = np.array([len(children.get(t, [])) for t in nodes])

    row = {
        "dataset": ds,
        "file": str(path),
        **read_header(path),
        **file_digests(path),
        "n_nodes": len(nodes),
        "n_obsolete_dropped": None,          # filled by caller
        "n_isa_edges": len(edges),
        "n_roots": len(roots),
        "n_leaves": int((nchild_all == 0).sum()),
        "leaf_share": float((nchild_all == 0).mean()),
        "n_internal": len(internal),
        "max_depth": int(dvals.max()),
        "mean_depth": float(dvals.mean()),
        "median_depth": float(np.median(dvals)),
        "frac_depth_ge7": float((dvals >= 7).mean()),
        "n_unreachable_from_roots": int(len(nodes) - len(dvals)),
        "avg_branching_all_nodes": float(len(edges) / len(nodes)),
        "avg_branching_internal": float(branch_internal.mean()),
        "median_branching_internal": float(np.median(branch_internal)),
        "max_branching": int(branch_internal.max()),
        "mean_parents": float(npar.mean()),
        "max_parents": int(npar.max()),
        "multi_parent_share": float((npar >= 2).mean()),
        "label_coverage": float(np.mean([1.0 if terms[t].name else 0.0 for t in nodes])),
        "def_coverage": float(np.mean([1.0 if terms[t].definition else 0.0 for t in nodes])),
        "syn_coverage": float(np.mean([1.0 if terms[t].synonyms else 0.0 for t in nodes])),
        "mean_synonyms": float(np.mean([len(terms[t].synonyms) for t in nodes])),
        "mean_label_tokens": float(np.mean([len(terms[t].name.split()) for t in nodes])),
    }

    extra = []
    if ds == "go":
        ns = namespaces(path)
        cnt = Counter(ns.get(t, "MISSING") for t in nodes)
        cross = sum(1 for p, c in edges if ns.get(p) != ns.get(c))
        row["n_cross_namespace_isa_edges"] = cross
        for name in sorted(cnt):
            sub = {t for t in nodes if ns.get(t, "MISSING") == name}
            sub_edges = [(p, c) for p, c in edges if p in sub and c in sub]
            sp, sc = build_parent_child_maps(sub_edges)
            sroots = find_roots(sub, sp)
            sdepth = compute_min_depths(sroots, sc)
            sd = np.array([sdepth[t] for t in sub if t in sdepth]) if sdepth else np.array([0])
            sinternal = [t for t in sub if sc.get(t)]
            snpar = np.array([len(sp.get(t, [])) for t in sub])
            extra.append({
                "dataset": "go", "namespace": name, "n_nodes": len(sub),
                "n_isa_edges": len(sub_edges), "n_roots": len(sroots),
                "max_depth": int(sd.max()), "mean_depth": float(sd.mean()),
                "avg_branching_internal": float(np.mean([len(sc[t]) for t in sinternal]))
                if sinternal else float("nan"),
                "multi_parent_share": float((snpar >= 2).mean()),
                "root_ids": ";".join(sroots[:5]),
            })
    else:
        row["n_cross_namespace_isa_edges"] = 0

    row["root_ids"] = ";".join(f"{r}({terms[r].name})" for r in roots[:6])
    return row, extra


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="CAST_ROOT/code_HyEm")
    ap.add_argument("--out_dir", default="CAST_ROOT/reports/phase2")
    args = ap.parse_args()
    repo = Path(args.repo)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows, ns_rows = [], []
    for ds, rel in PINNED.items():
        p = repo / rel
        if not p.exists():
            print(f"[skip] {ds}: {p} missing")
            continue
        r, e = describe(ds, p)
        rows.append(r)
        ns_rows += e
        print(f"[stats] {ds}: {r['n_nodes']} nodes / {r['n_isa_edges']} edges / "
              f"{r['n_roots']} roots / branch_internal {r['avg_branching_internal']:.2f} / "
              f"multi-parent {r['multi_parent_share']:.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(Path(args.repo).parent / "reports/phase2/_t224_ontology_stats_raw.csv", index=False)
    (out / "_t224_go_namespaces.json").write_text(json.dumps(ns_rows, indent=2))
    print(json.dumps(ns_rows, indent=2))
    print("[write] _t224_ontology_stats_raw.csv")


if __name__ == "__main__":
    main()
