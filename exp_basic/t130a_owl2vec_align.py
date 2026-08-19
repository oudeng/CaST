#!/usr/bin/env python
"""T13.0a -- put an OWL2Vec* embedding into a run directory, aligned.

The alignment contract is the one T2.19 established for the random-walk family:
`u_hyem.npy` is the single array every downstream stage reads as "the structural
embedding", so replacing it and leaving everything else untouched makes the
adapter architecture and objective, the HNSW settings, the candidate pooling,
the reranker and the evaluation literally the same lines of code for every
family. This script does that for OWL2Vec*.

Two things it checks rather than assumes:

  coverage   every concept in the run's node list must have a vector. OWL2Vec*
             embeds IRIs; our runs key on OBO CURIEs, so the map is
             HP:0000001 <-> http://purl.obolibrary.org/obo/HP_0000001. Nodes
             OWL2Vec* did not embed are reported, not silently zeroed.

  leakage    OWL2Vec* reads an OWL file, not our edge list, so under a
             leakage-free protocol it would otherwise see the held-out edges.
             The run's own edges_train.csv defines what may be observed; this
             refuses to write into a holdout cell unless the embedding was
             produced from an OWL file filtered to match, which is recorded in
             the sidecar written next to the vectors.

Writes reports/phase13/owl2vec_coverage.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT = Path("CAST_ROOT/reports/phase13")
OBO = "http://purl.obolibrary.org/obo/"


def curie(iri: str) -> str | None:
    """http://purl.obolibrary.org/obo/HP_0000001 -> HP:0000001"""
    if not iri.startswith(OBO):
        return None
    tail = iri[len(OBO):]
    if "_" not in tail:
        return None
    pre, _, num = tail.partition("_")
    if not num.isdigit():
        return None
    return f"{pre}:{num}"


def load_embedding(path: Path) -> dict[str, np.ndarray]:
    """Read the .npz that t130a_export_kv.py wrote from the OWL2Vec* venv.

    The gensim model itself cannot be opened here: OWL2Vec* needs its own
    interpreter, and loading its extension modules under this one fails on the
    numpy ABI. The export step keeps the two apart.
    """
    if path.suffix == ".npz":
        z = np.load(path, allow_pickle=True)
        return {str(k): v for k, v in zip(z["keys"], z["vectors"])}
    vecs = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split()
            if len(parts) < 3:
                continue
            vecs[parts[0]] = np.asarray(parts[1:], dtype=np.float32)
    return vecs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedding", required=True)
    ap.add_argument("--run", required=True, help="the *_seed<N> directory")
    ap.add_argument("--ontology", required=True)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--owl-filtered", default="",
                    help="the OWL file the embedding came from, if it was filtered")
    ap.add_argument("--l2", action="store_true",
                    help="L2-normalise, as the random-walk family is: the reranker scores "
                         "by Euclidean distance, so an unnormalised word2vec vector is "
                         "handicapped by its norm rather than by its content")
    ap.add_argument("--write", action="store_true",
                    help="actually replace u_hyem.npy (otherwise report only)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    run = Path(args.run)

    ids = [json.loads(l)["id"] for l in (run / "nodes.jsonl").open(encoding="utf-8")]
    raw = load_embedding(Path(args.embedding))
    by_curie = {}
    for k, v in raw.items():
        c = curie(k)
        if c is not None:
            by_curie[c] = v
    if args.l2:
        for k, v in by_curie.items():
            n = float(np.linalg.norm(v))
            if n > 0:
                by_curie[k] = v / n
    hit = [i for i in ids if i in by_curie]
    miss = [i for i in ids if i not in by_curie]
    dim = len(next(iter(by_curie.values()))) if by_curie else 0

    print(f"[{args.ontology} {args.protocol} s{args.seed}] "
          f"nodes {len(ids)}, embedded {len(hit)} ({len(hit)/len(ids):.4f}), "
          f"missing {len(miss)}, dim {dim}")
    if miss[:5]:
        print(f"  first missing: {miss[:5]}")

    # a holdout cell may only be written from an OWL that was filtered for it
    if args.protocol != "full" and not args.owl_filtered:
        print("  REFUSING to write: a leakage-free protocol needs a filtered OWL "
              "(pass --owl-filtered); the unfiltered embedding has seen the held-out edges")
        args.write = False

    if args.write and by_curie:
        M = np.zeros((len(ids), dim), dtype=np.float32)
        for j, i in enumerate(ids):
            if i in by_curie:
                M[j] = by_curie[i]
        if miss:
            # a node with no vector gets the mean, which is the least informative
            # point of the space; zeroing would make it maximally close to nothing
            M[[j for j, i in enumerate(ids) if i not in by_curie]] = M[
                [j for j, i in enumerate(ids) if i in by_curie]].mean(0)
        tgt = run / "u_hyem.npy"
        keep = run / "u_margin_before_owl2vec.npy"
        if tgt.exists() and not keep.exists():
            np.save(keep, np.load(tgt))
        np.save(tgt, M)
        (run / "owl2vec_source.json").write_text(json.dumps(
            {"embedding": str(args.embedding), "owl_filtered": args.owl_filtered,
             "coverage": len(hit) / len(ids), "dim": dim, "l2_normalised": args.l2},
            indent=2), encoding="utf-8")
        print(f"  wrote {tgt} {M.shape}")

    row = {"ontology": args.ontology, "protocol": args.protocol, "seed": args.seed,
           "n_nodes": len(ids), "n_embedded": len(hit),
           "coverage": len(hit) / len(ids), "dim": dim,
           "owl_filtered": args.owl_filtered or "(none: full protocol)",
           "l2": bool(args.l2), "written": bool(args.write)}
    f = OUT / "owl2vec_coverage.csv"
    df = pd.concat([pd.read_csv(f), pd.DataFrame([row])]) if f.exists() \
        else pd.DataFrame([row])
    df.to_csv(f, index=False)


if __name__ == "__main__":
    main()
