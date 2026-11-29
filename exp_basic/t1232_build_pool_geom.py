#!/usr/bin/env python
"""T123.2 -- build ONE cell's test pool into a new directory, with the geometry
of the structural embedding chosen explicitly; then verify it in a second process.

Why this exists. The published CaST numbers come from pools built on the Lorentz
cells. To score the same system on the Euclidean
cells, a pool has to be built from them. `t816_engine.build_pool` takes neither a
directory nor a geometry: the pool directory is the module name `POOL`, the cell
name comes from `t255_seeds5_routing.cell()` which reads the module constant
`GEOM`, and the index and candidate-cache directories are `IDX5` and `CACHE5`
there. The approach taken here: import the original modules and
rebind those four names IN THIS PROCESS ONLY. No source file is edited, and every
pool is produced by the code that produced the published pools.

Conditions this approach must meet, and where each is met
  1.1 census of every binding and read of the four names in the import closure:
      made once by a separate script (run before this script existed;
      4 module-level bindings, no from-import copy, no default-argument capture).
  1.2 one fresh interpreter per pool: `build` handles exactly one cell and exits.
  1.3 before anything is written, every target path is resolved through the
      engine's OWN name lookups, asserted to lie inside --root, and asserted NOT
      to exist. `build_pool` returns a cached file when one exists; a missed
      rebinding would otherwise read a Lorentz pool back as a Euclidean one.
      An audit hook additionally refuses, for the rest of the process, any open
      of a file under the published pool / routing directories and any write
      outside --root (hnswlib's own C++ file I/O is not seen by the hook; its
      paths are the asserted ones).
  1.4 after a Euclidean pool is built (`verify`, separate process): the run
      directory's geometry field is euclidean; meta (k1, b) equals FINAL_CONFIG;
      on the common (query, candidate) pairs sE and sB are bit-identical to the
      published Lorentz pool; sH is not.
  1.5 the gate: `--geometry lorentz` rebuilds an existing cell into --root, and
      `verify` requires every array of the cache and of the pool to equal the
      published one exactly, and otherwise measures the difference.

    cd code_HyEm && python -B exp_basic/t1232_build_pool_geom.py build \
        --ds do --proto inductive --seed 0 --geometry lorentz \
        --root data_R1/p123_geom/lorentz_gate_run1
    cd code_HyEm && python -B exp_basic/t1232_build_pool_geom.py verify  (same arguments)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "code_HyEm" / "data_R1"
NEW_BASE = DATA / "p123_geom"
PUB_POOL = DATA / "p8_pool"
PUB_IDX5 = DATA / "routing" / "idx5"
PUB_CACHE5 = DATA / "routing" / "cache5"
PROTECTED = [DATA / "p8_pool", DATA / "p8_channel", DATA / "p8_cast4", DATA / "routing"]
OVERRIDE = ROOT / "reports" / "phase17" / "bm25_override_all.csv"   # the adopted one
MANIFEST = ROOT / "reports" / "phase123" / "a0_protect" / "manifest_start.tsv"
LOGS = ROOT / "reports" / "phase123" / "a2_geometry"
SUBSET = {"hpo": 20000, "do": 20000, "go": 60000}


def sha256(p: Path, buf=1 << 22) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while c := f.read(buf):
            h.update(c)
    return h.hexdigest()


def inside(p: Path, root: Path) -> bool:
    p, root = Path(os.path.abspath(p)), Path(os.path.abspath(root))
    return root == p or root in p.parents


def resolve_root(arg: str) -> Path:
    root = Path(os.path.abspath(arg))
    if not inside(root, NEW_BASE) or root == NEW_BASE:
        raise SystemExit(f"--root must be a sub-directory of {NEW_BASE}, got {root}")
    if any(inside(root, d) for d in PROTECTED):
        raise SystemExit("--root lies inside a protected directory")
    return root


def names(ds, proto, s, geometry):
    c = f"{ds}_n{SUBSET[ds]}_{geometry}_{proto}_d256_s{s}t{s}"
    return {"cell": c, "pool": f"{c}_test_bm25ov.npz", "cache": f"{c}_test.npz",
            "side": f"{c}_test_side.json", "hyem": f"hyem_{c}.bin",
            "text": f"text_{ds}_{proto}_s{s}.bin"}


def write_new(p: Path, text: str) -> None:
    if p.exists():
        raise SystemExit(f"{p} exists; never overwritten")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


# --------------------------------------------------------------------------- #
def cmd_build(a) -> int:
    root = resolve_root(a.root)
    ds, proto, s, geom = a.ds, a.proto, a.seed, a.geometry
    N = names(ds, proto, s, geom)
    for v in ("CAST_TEMPORAL", "CAST_BM25_OVERRIDE"):
        if os.environ.get(v):
            raise SystemExit(f"{v} is set in the environment; start from a clean one")
    assert OVERRIDE.is_file()
    os.environ["CAST_BM25_OVERRIDE"] = str(OVERRIDE)

    sys.path.insert(0, str(HERE))
    import numpy as np
    import torch
    import t255_seeds5_routing as R
    import t816_engine as E

    # ---- the four names, before and after
    before = {"GEOM": R.GEOM, "IDX5": str(R.IDX5), "CACHE5": str(R.CACHE5), "POOL": str(E.POOL)}
    assert before == {"GEOM": "lorentz", "IDX5": str(PUB_IDX5), "CACHE5": str(PUB_CACHE5),
                      "POOL": str(PUB_POOL)}, f"unexpected module state: {before}"
    assert E.cell is R.cell and E.get_cache is R.get_cache and E.run_of is R.run_of
    R.GEOM = geom
    R.IDX5 = root / "idx5"
    R.CACHE5 = root / "cache5"
    E.POOL = root / "pool"

    # ---- targets, resolved through the engine's own lookups (condition 1.3 above)
    cell = E.cell(ds, proto, s, s)
    assert cell == N["cell"] and f"_{geom}_" in cell, cell
    run = E.run_of(ds, proto, s, s)
    assert run.is_dir(), f"run directory missing: {run}"
    assert f"_{geom}_" in str(run)
    acfg = json.loads((run / "train_adapter_config.json").read_text(encoding="utf-8"))
    assert acfg["geometry"] == geom, f"run dir says {acfg['geometry']!r}, asked for {geom!r}"
    tag = "_bm25ov"                       # t816_engine L170-171, split = test
    T = {"pool": E.POOL / f"{cell}_test{tag}.npz",
         "cache": R.CACHE5 / f"{cell}_test.npz",
         "side": R.CACHE5 / f"{cell}_test_side.json",
         "hyem": R.IDX5 / f"hyem_{cell}.bin",
         "text": R.IDX5 / f"text_{ds}_{proto}_s{s}.bin"}
    assert {k: v.name for k, v in T.items()} == {k: N[k] for k in T}
    for k, p in T.items():
        assert inside(p, root), f"{k} target escapes --root: {p}"
        assert not any(inside(p, d) for d in PROTECTED), f"{k} target is protected: {p}"
    for k in ("pool", "cache", "side", "hyem"):
        if T[k].exists():
            raise SystemExit(f"{k} target already exists, refusing to read it back: {T[k]}")

    # ---- the text index is geometry-independent (emb_nodes.npy is byte-identical
    # across the pair, checked beforehand); use the published file, copied
    for d in ("idx5", "cache5", "pool"):
        (root / d).mkdir(parents=True, exist_ok=True)
    src = PUB_IDX5 / N["text"]
    rel = src.relative_to(ROOT).as_posix()
    want = next(l.split("\t")[0] for l in MANIFEST.read_text().splitlines()
                if l.endswith("\t" + rel))
    if not T["text"].exists():
        shutil.copy2(src, T["text"])
    assert sha256(T["text"]) == want, "text index copy differs from the A0 manifest"

    # ---- from here on: no read of the published pool/routing dirs, no write
    # outside --root (and this cell's log)
    log_p = LOGS / "build_logs" / f"{root.name}__{cell}.json"
    if log_p.exists():
        raise SystemExit(f"{log_p} exists; never overwritten")
    log_p.parent.mkdir(parents=True, exist_ok=True)
    allowed_w = [str(root) + os.sep, "/tmp/", "/dev/", str(log_p.parent) + os.sep]
    prot = [str(d) + os.sep for d in PROTECTED]
    WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

    def hook(event, args):
        if event == "open":
            path, mode, flags = (list(args) + [None, None])[:3]
            if not isinstance(path, (str, bytes, os.PathLike)):
                return
            p = os.path.abspath(os.fsdecode(path))
            if any(p.startswith(d) for d in prot):
                raise RuntimeError(f"guard: open of a protected path: {p}")
            w = (isinstance(mode, str) and any(c in mode for c in "wax+")) or \
                (isinstance(flags, int) and bool(flags & WRITE_FLAGS))
            if w and not any(p.startswith(x) or p == x for x in allowed_w):
                raise RuntimeError(f"guard: write outside --root: {p}")
        elif event in ("os.mkdir", "os.remove", "os.rmdir", "os.rename", "os.truncate"):
            # (path, dir_fd) / (path, mode, dir_fd) / (src, dst, src_dir_fd, dst_dir_fd).
            # tempfile's cleanup removes entries relative to a directory handle;
            # resolve the handle, or the name would be read against the cwd.
            if event == "os.rename":
                pairs = [(args[0], args[2] if len(args) > 2 else None),
                         (args[1], args[3] if len(args) > 3 else None)]
            else:
                pairs = [(args[0], args[-1] if len(args) > 1 else None)]
            for x, dfd in pairs:
                if not isinstance(x, (str, bytes, os.PathLike)):
                    continue
                x = os.fsdecode(x)
                # CPython reports "no dir_fd" as -1
                if isinstance(dfd, int) and not isinstance(dfd, bool) and dfd >= 0 \
                        and not os.path.isabs(x) and event != "os.truncate":
                    x = os.path.join(os.readlink(f"/proc/self/fd/{dfd}"), x)
                p = os.path.abspath(x)
                if not any(p.startswith(y) or p + os.sep == y for y in allowed_w):
                    raise RuntimeError(f"guard: {event} outside --root: {p}")

    sys.addaudithook(hook)

    t0 = time.time()
    P = E.build_pool(ds, proto, s, "test")
    secs = time.time() - t0

    for k in ("pool", "cache", "side", "hyem"):
        assert T[k].is_file(), f"{k} was not written where asserted: {T[k]}"
    fc = json.loads((ROOT / "FINAL_CONFIG.json").read_text(encoding="utf-8"))
    want_kb = [float(x) for x in fc["bm25_params"][proto][ds][f"seed{s}"]]
    got_kb = [float(P["meta"]["k1"]), float(P["meta"]["b"])]
    assert got_kb == want_kb, f"(k1, b) = {got_kb}, FINAL_CONFIG says {want_kb}"
    import hnswlib
    rec = {
        "cell": cell, "geometry_requested": geom, "run_dir": str(run.relative_to(ROOT)),
        "run_dir_geometry_field": acfg["geometry"], "root": str(root.relative_to(ROOT)),
        "module_names_before": {k: v.replace(str(ROOT) + "/", "") for k, v in before.items()},
        "module_names_rebound": {"GEOM": R.GEOM, "IDX5": str(R.IDX5.relative_to(ROOT)),
                                 "CACHE5": str(R.CACHE5.relative_to(ROOT)),
                                 "POOL": str(E.POOL.relative_to(ROOT))},
        "bm25_override": str(OVERRIDE.relative_to(ROOT)), "meta": P["meta"],
        "k1_b_equals_final_config": True, "build_seconds": round(secs, 1),
        "n_queries": int(len(P["qids"])), "n_candidates": int(P["cand"].size),
        "outputs": {k: {"path": str(T[k].relative_to(ROOT)), "bytes": T[k].stat().st_size,
                        "sha256": sha256(T[k])} for k in T},
        "text_index_source": rel, "text_index_sha_equals_manifest": True,
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "torch": torch.__version__, "hnswlib": getattr(hnswlib, "__version__", "?")},
        "threads": {"torch": torch.get_num_threads(),
                    **{v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                      "OPENBLAS_NUM_THREADS")}},
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
    }
    write_new(log_p, json.dumps(rec, indent=2) + "\n")
    print(f"[t1232] built {cell} in {secs:.1f}s -> {root.relative_to(ROOT)}  "
          f"({rec['n_queries']} queries, {rec['n_candidates']} candidates)")
    return 0


# --------------------------------------------------------------------------- #
def _load(p: Path) -> dict:
    import numpy as np
    z = np.load(p, allow_pickle=True)
    return {k: z[k] for k in z.files}


def _cmp(a, b) -> dict:
    import numpy as np
    if a.shape != b.shape:
        return {"equal": False, "shape": [list(a.shape), list(b.shape)]}
    if a.dtype.kind == "f":
        same = a.view(np.uint32 if a.dtype.itemsize == 4 else np.uint64) == \
               b.view(np.uint32 if b.dtype.itemsize == 4 else np.uint64)
        n = int((~same).sum())
        return {"equal": n == 0, "n_differ": n, "n": int(a.size),
                "max_abs_diff": float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())
                if a.size else 0.0}
    n = int((a != b).sum()) if a.dtype.kind != "O" else int(sum(x != y for x, y in zip(a, b)))
    return {"equal": n == 0, "n_differ": n, "n": int(a.size)}


def cmd_verify(a) -> int:
    import numpy as np
    root = resolve_root(a.root)
    ds, proto, s, geom = a.ds, a.proto, a.seed, a.geometry
    N, L = names(ds, proto, s, geom), names(ds, proto, s, "lorentz")
    out_p = LOGS / "pool_checks" / f"{root.name}__{N['cell']}.json"
    new = _load(root / "pool" / N["pool"])
    pub = _load(PUB_POOL / L["pool"])
    res = {"cell": N["cell"], "root": str(root.relative_to(ROOT)), "geometry": geom,
           "compared_with": str((PUB_POOL / L["pool"]).relative_to(ROOT))}
    ok = True

    if geom == "lorentz":            # the gate: everything must be the published bytes' content
        keys = sorted(set(new) | set(pub))
        res["pool_arrays"] = {k: (_cmp(new[k], pub[k]) if k in new and k in pub and k != "meta"
                                  else {"equal": k in new and k in pub
                                        and json.loads(str(new[k])) == json.loads(str(pub[k]))})
                              for k in keys}
        cn, cp = _load(root / "cache5" / N["cache"]), _load(PUB_CACHE5 / L["cache"])
        res["cache_arrays"] = {}
        for k in sorted(set(cn) | set(cp)):
            if k not in cn or k not in cp:
                res["cache_arrays"][k] = {"equal": False, "missing_in": "new" if k not in cn else "published"}
            elif cn[k].dtype.kind in "OUS" and cn[k].ndim == 0:
                x, y = str(cn[k]), str(cp[k])
                try:
                    jx, jy = json.loads(x), json.loads(y)
                    # the cache meta records the source directory as an absolute path
                    res["cache_arrays"][k] = {"equal": jx == jy,
                                              "differing_keys": sorted(q for q in set(jx) | set(jy)
                                                                       if jx.get(q) != jy.get(q))}
                except Exception:
                    res["cache_arrays"][k] = {"equal": x == y}
            else:
                res["cache_arrays"][k] = _cmp(cn[k], cp[k])
        sn = json.loads((root / "cache5" / N["side"]).read_text())
        sp = json.loads((PUB_CACHE5 / L["side"]).read_text())
        res["side_json_equal"] = sn == sp
        res["hyem_index_sha_equal"] = sha256(root / "idx5" / N["hyem"]) == sha256(PUB_IDX5 / L["hyem"])
        res["pool_file_sha_equal"] = sha256(root / "pool" / N["pool"]) == sha256(PUB_POOL / L["pool"])
        ok = (all(v["equal"] for v in res["pool_arrays"].values())
              and all(v["equal"] for v in res["cache_arrays"].values()) and res["side_json_equal"])
        res["verdict"] = "IDENTICAL to the published cache and pool" if ok else "NOT identical"
    else:
        run = DATA / "seeds5" / N["cell"] / ds / f"{SUBSET[ds]}_seed{s}"
        g = json.loads((run / "train_adapter_config.json").read_text())["geometry"]
        fc = json.loads((ROOT / "FINAL_CONFIG.json").read_text(encoding="utf-8"))
        meta = json.loads(str(new["meta"]))
        res["c1_run_dir_geometry"] = g
        res["c2_meta_k1_b"] = [float(meta["k1"]), float(meta["b"])]
        res["c2_final_config_k1_b"] = [float(x) for x in fc["bm25_params"][proto][ds][f"seed{s}"]]
        same_q = {k: _cmp(new[k], pub[k])["equal"]
                  for k in ("qids", "layer", "answerable", "focus", "n_gold", "node_ids")}
        res["query_side_arrays_equal"] = same_q
        nq, nn = len(new["qids"]), len(new["node_ids"])

        def keyed(P):
            seg = np.repeat(np.arange(nq), np.diff(P["offsets"]))
            return seg.astype(np.int64) * nn + P["cand"].astype(np.int64)
        kn, kp = keyed(new), keyed(pub)
        assert np.unique(kn).size == kn.size and np.unique(kp).size == kp.size
        common, i_n, i_p = np.intersect1d(kn, kp, return_indices=True)
        res["n_pairs_new"], res["n_pairs_published"], res["n_pairs_common"] = \
            int(kn.size), int(kp.size), int(common.size)
        for k in ("sE", "sB", "sT", "sV", "sH", "inE", "inB", "inT", "inH", "is_gold"):
            res[f"common_{k}"] = _cmp(new[k][i_n], pub[k][i_p])
        res["c3_sE_sB_bit_identical"] = bool(res["common_sE"]["equal"] and res["common_sB"]["equal"])
        res["c4_sH_differs"] = res["common_sH"]["n_differ"] > 0
        res["sH_fraction_identical"] = 1 - res["common_sH"]["n_differ"] / max(common.size, 1)
        ok = (g == "euclidean" and res["c2_meta_k1_b"] == res["c2_final_config_k1_b"]
              and all(same_q.values()) and res["c3_sE_sB_bit_identical"] and res["c4_sH_differs"])
        res["verdict"] = "four conditions hold" if ok else "A CONDITION FAILED"
    write_new(out_p, json.dumps(res, indent=2) + "\n")
    print(f"[t1232] verify {N['cell']}: {res['verdict']} -> {out_p.relative_to(ROOT)}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--ds", required=True, choices=sorted(SUBSET))
        p.add_argument("--proto", required=True, choices=["inductive", "full", "edge_holdout"])
        p.add_argument("--seed", required=True, type=int, choices=range(5))
        p.add_argument("--geometry", required=True, choices=["lorentz", "euclidean"])
        p.add_argument("--root", required=True)
    a = ap.parse_args()
    return {"build": cmd_build, "verify": cmd_verify}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
