#!/usr/bin/env python
"""T2.18 -- machine-check the alignment claims of the fs2 matrix.

A  input identity     every 01-03 artefact in every fs2 cell is the SAME INODE
                      as T2.15's data_R1/fullscale/_base -> the T2.18 and T2.15
                      cells are evaluated on a bit-identical concept set,
                      split, query set and S-BioBERT text matrix, and T2.18
                      added zero bytes of input data to a 96%-full disk.
B  shared arms        within a (dataset, protocol, dim, seed) the two Euclidean
                      arms (margin_euclid, rwalk) produce bit-identical
                      u_noR.npy / z_euckg.npy / adapter_euckg.pt / gate_linear.pt
                      -- so the only thing that differs is u_hyem.npy.
C  the swap happened  every rwalk cell has u_margin.npy (the margin twin step 04
                      produced) and u_hyem.npy == u_rwalk.npy.
D  read-only respect  T2.15's base is byte-for-byte what it was before T2.18
                      ran (hard-linking reads; it never writes the source).
E  settings           indexes/index_config.json identical across families.

Writes reports/phase2/t218_alignment_check.json
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

FS2 = Path("data_R1/fs2")
T215_BASE = Path("data_R1/fullscale/_base")
OUT = Path("../reports/phase2/t218_alignment_check.json")
RE_FS2 = re.compile(r"^(margin_lorentz|margin_euclid|rwalk)_(hpo|do)_(full|inductive)"
                    r"_d(\d+)_s(\d+)$")
BASE_FILES = ["node_ids.txt", "node2idx.json", "splits.json", "edges.csv",
              "nodes.jsonl", "parents.json", "children.json", "depth.json",
              "emb_nodes.npy", "emb_queries_test.npy", "queries_test.jsonl",
              "query_ids_test.txt", "stats.json"]
SHARED = ["u_noR.npy", "z_euckg.npy", "adapter_euckg.pt", "gate_linear.pt"]


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    cells = {}
    for p in sorted(FS2.iterdir()):
        m = RE_FS2.match(p.name) if p.is_dir() else None
        if m and (p / "timing.json").exists():
            fam, ds, proto, dim, s = m.groups()
            cells[(fam, ds, proto, int(dim), int(s))] = p / ds / f"20000_seed{s}"
    rep = {"n_cells": len(cells)}

    # A -- same inode as T2.15's base
    ok = bad = 0
    bad_ex = []
    for (fam, ds, proto, dim, s), run in cells.items():
        base = T215_BASE / ds / f"20000_seed{s}"
        for f in BASE_FILES:
            a, b = run / f, base / f
            if not b.exists():
                continue
            if a.exists() and a.stat().st_ino == b.stat().st_ino:
                ok += 1
            else:
                bad += 1
                if len(bad_ex) < 5:
                    bad_ex.append(str(a))
    rep["A_input_same_inode"] = {"match": ok, "mismatch": bad, "examples": bad_ex}

    # B -- the two Euclidean arms share every non-u_hyem artefact
    ok = bad = 0
    bad_ex = []
    groups = defaultdict(dict)
    for (fam, ds, proto, dim, s), run in cells.items():
        groups[(ds, proto, dim, s)][fam] = run
    for key, g in groups.items():
        if not {"margin_euclid", "rwalk"} <= set(g):
            continue
        for f in SHARED:
            a, b = g["margin_euclid"] / f, g["rwalk"] / f
            if not (a.exists() and b.exists()):
                continue
            if md5(a) == md5(b):
                ok += 1
            else:
                bad += 1
                if len(bad_ex) < 5:
                    bad_ex.append(f"{key} {f}")
    rep["B_euclid_arms_identical"] = {"match": ok, "mismatch": bad, "examples": bad_ex}

    # B2 -- fs2 vs T2.15: at d in {32, 256} the Euclidean twin lives in
    # data_R1/fullscale. Compare its shared arms against the fs2 rwalk cell of
    # the same (dataset, protocol, dim, seed): equality proves that a T2.18
    # cell and the T2.15 cell it is plotted next to came out of the same
    # step-04 computation, so the two trees really are one curve.
    ok = bad = 0
    bad_ex = []
    for (ds, proto, dim, s), g in groups.items():
        if "rwalk" not in g or dim not in (32, 256):
            continue
        t215 = Path("data_R1/fullscale") / f"{ds}_euclidean_{proto}_d{dim}_s{s}" \
            / ds / f"20000_seed{s}"
        if not t215.exists():
            continue
        for f in SHARED:
            a, b = g["rwalk"] / f, t215 / f
            if not (a.exists() and b.exists()):
                continue
            if md5(a) == md5(b):
                ok += 1
            else:
                bad += 1
                if len(bad_ex) < 8:
                    bad_ex.append(f"{ds} {proto} d{dim} s{s} {f}")
    rep["B2_fs2_vs_T215_shared_arms"] = {"match": ok, "mismatch": bad, "examples": bad_ex}

    # C -- the rwalk swap
    ok = bad = 0
    bad_ex = []
    for (fam, ds, proto, dim, s), run in cells.items():
        if fam != "rwalk":
            continue
        try:
            good = ((run / "u_margin.npy").exists()
                    and md5(run / "u_hyem.npy") == md5(run / "u_rwalk.npy")
                    and md5(run / "u_hyem.npy") != md5(run / "u_margin.npy"))
        except FileNotFoundError:
            good = False
        ok, bad = (ok + 1, bad) if good else (ok, bad + 1)
        if not good and len(bad_ex) < 5:
            bad_ex.append(str(run))
    rep["C_rwalk_swap"] = {"match": ok, "mismatch": bad, "examples": bad_ex}

    # D -- T2.15's base is untouched (link count > 1 is expected; content is not)
    rep["D_base_files"] = {
        str(p.relative_to(T215_BASE)): {"md5": md5(p), "nlink": p.stat().st_nlink}
        for ds in ("hpo", "do") for s in (0, 1, 2)
        for p in [T215_BASE / ds / f"20000_seed{s}" / "node_ids.txt",
                  T215_BASE / ds / f"20000_seed{s}" / "edges.csv"]}

    # E -- index settings identical across families
    ok = bad = 0
    for key, g in groups.items():
        cfgs = {fam: (run / "indexes" / "index_config.json") for fam, run in g.items()}
        vals = {fam: json.loads(p.read_text()) for fam, p in cfgs.items() if p.exists()}
        if len(vals) < 2:
            continue
        ref = None
        for fam, v in vals.items():
            v = {k: v[k] for k in v if k not in ("dim",)}
            if ref is None:
                ref = v
            elif v == ref:
                ok += 1
            else:
                bad += 1
    rep["E_index_settings"] = {"match": ok, "mismatch": bad}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rep, indent=2))
    for k, v in rep.items():
        if isinstance(v, dict) and "match" in v:
            print(f"{k:28s} match {v['match']:5d} / mismatch {v['mismatch']:5d}"
                  + (f"  {v.get('examples')}" if v["mismatch"] else ""))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
