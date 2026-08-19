#!/usr/bin/env python
"""T12.2 -- does the five-channel system's weight vector transfer across ontologies?

The paper claims the published constants transfer: chosen on two ontologies and
applied untouched to a third, they cost at most 0.016. That was measured for the
four-channel system in T8.17. The five-channel variant (both traversal
aggregations, `cast5`) has never been through the same test, so the transfer
claim is currently asserted for a system it was not measured on.

Same semantics as T8.17's LOO: for each held-out ontology, take the argmax over
the *other two* ontologies' validation cells within the same protocol, and
evaluate that point on the held-out ontology's test split. `percell` and
`frozen` are recomputed here too so the three modes come from one code path and
one grid; the grid is 0.1, as in T8.28, because a five-channel simplex at 0.05
is 10,626 points.

Writes reports/phase12/loo_5channel.{csv,md}.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t251_common import REPO
from t816_engine import Cell, build_pool
from t828_channel_design import GRIDS, SYSTEMS

OUT = Path("CAST_ROOT/reports/phase12")
DUMP = REPO / "data_R1" / "p8_channel"
DATASETS = ["hpo", "do", "go"]
PROTOCOLS = ["inductive", "edge_holdout", "full"]
SEEDS = [0, 1, 2, 3, 4]
DSN = {"hpo": "HPO", "do": "DO", "go": "GO"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--protocols", nargs="*", default=PROTOCOLS)
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--systems", nargs="*", default=["cast4_max", "cast5"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    keys = [(ds, p, s) for ds in args.datasets for p in args.protocols
            for s in args.seeds]
    Pv, Pt = {}, {}
    for k in keys:
        try:
            Pv[k] = build_pool(*k, "val")
            Pt[k] = build_pool(*k, "test")
        except FileNotFoundError:
            Pv.pop(k, None)
    keys = [k for k in keys if k in Pv and k in Pt]
    missing = [k for k in keys if "sV" not in Pv[k]]
    if missing:
        raise SystemExit(f"{len(missing)} pools lack the V channel; rerun t828 --rebuild")
    print(f"[cells] {len(keys)}")

    rows, pq_rows = [], []
    for name in args.systems:
        chs, G = SYSTEMS[name], GRIDS[name]
        V = np.empty((len(keys), len(G)))
        for i, k in enumerate(keys):
            C = Cell(Pv[k], chs)
            sel = np.asarray(Pv[k]["answerable"], bool)
            V[i] = [C.hits_at(w, sel=sel).mean() for w in G]
        idx = {k: i for i, k in enumerate(keys)}
        print(f"[sweep] {name}: {len(G)} grid points x {len(keys)} cells")

        for k in keys:
            i = idx[k]
            # frozen is per protocol, as published
            same_proto = [idx[k2] for k2 in keys if k2[1] == k[1]]
            j_fr = int(np.argmax(V[same_proto].mean(axis=0)))
            j_pc = int(np.argmax(V[i]))
            others = [idx[k2] for k2 in keys if k2[0] != k[0] and k2[1] == k[1]]
            j_loo = int(np.argmax(V[others].mean(axis=0))) if others else j_pc

            C = Cell(Pt[k], chs)
            sel = np.asarray(Pt[k]["answerable"], bool)
            got = {m: C.hits_at(G[j], sel=sel)
                   for m, j in (("percell", j_pc), ("frozen", j_fr), ("loo", j_loo))}
            rows.append({
                "system": name, "dataset": k[0], "protocol": k[1], "seed": k[2],
                "n": int(sel.sum()),
                **{f"test_{m}": float(v.mean()) for m, v in got.items()},
                "frozen_minus_percell": float(got["frozen"].mean() - got["percell"].mean()),
                "loo_minus_percell": float(got["loo"].mean() - got["percell"].mean()),
                **{f"loo_{c}": G[j_loo].get(c, 0.0) for c in "EBHTV"},
                **{f"frozen_{c}": G[j_fr].get(c, 0.0) for c in "EBHTV"}})
            d = pd.DataFrame({"qid": np.asarray(Pt[k]["qids"])[sel],
                              "layer": np.asarray(Pt[k]["layer"])[sel],
                              **{f"{name}__{m}": v for m, v in got.items()}})
            d["dataset"], d["protocol"], d["seed"] = k
            pq_rows.append(d)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "loo_5channel.csv", index=False)
    print(f"[write] loo_5channel.csv ({len(df)})")

    # per (system, protocol): worst and best of the three ontologies x five seeds
    lines = ["| system | protocol | frozen − per-cell | LOO − per-cell |",
             "|---|---|---|---|"]
    print("\n=== transfer cost, worst and best over the 15 cells of each protocol ===")
    for name in args.systems:
        for proto in args.protocols:
            g = df[(df.system == name) & (df.protocol == proto)]
            if g.empty:
                continue
            fr = f"[{g.frozen_minus_percell.min():+.4f}, {g.frozen_minus_percell.max():+.4f}]"
            lo = f"[{g.loo_minus_percell.min():+.4f}, {g.loo_minus_percell.max():+.4f}]"
            lines.append(f"| `{name}` | `{proto}` | {fr} | {lo} |")
            print(f"  {name:10s} {proto:13s} frozen {fr}   LOO {lo}")
    (OUT / "loo_5channel.md").write_text(
        "# T12.2 五通道的 leave-one-ontology-out 迁移代价\n\n"
        "每协议内冻结；LOO 在同协议的另外两个本体上选点，用到留出的那个本体的 test。\n"
        "区间是该协议 15 个格子（3 本体 × 5 seed）的最差与最好。\n\n"
        + "\n".join(lines) + "\n", encoding="utf-8")
    pd.concat(pq_rows, ignore_index=True).to_csv(DUMP / "loo5_perquery.csv", index=False)


if __name__ == "__main__":
    main()
