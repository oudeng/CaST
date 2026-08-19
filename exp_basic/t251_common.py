#!/usr/bin/env python
"""T2.5.1 -- shared layout / loading helpers for stratum-aware routing.

One module so the cache builder, the discriminator and the aggregator all agree
on which run directory a cell lives in, which queries are in scope, and how a
stratum label is produced.

Read-only with respect to every run tree; everything written goes under
data_R1/routing/ or reports/phase2_5/.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from hyem.eval.stratify import (adaptive_stopwords, make_stopwords, normalize,
                                stratify_queries, tokens)
from hyem.io import read_jsonl

# dataset -> (run tree relative to REPO, subset size the builder used)
TREES = {
    "hpo": ("data_R1/fullscale", 20000),
    "do": ("data_R1/fullscale", 20000),
    "go": ("data_R1/go", 60000),
}
DATASETS = ["hpo", "do", "go"]
PROTOCOLS = ["inductive", "full"]
DIMS = [32, 256]
SEEDS = [0, 1, 2]
GEOMETRY = "lorentz"          # QuAM's shipped arm; Phase 2 verdict G0
ADAPTIVE_THRESHOLD = 0.02     # decision D12
QUERY_FRAME_THRESHOLD = 0.20  # template-frame tokens, learned on the TRAIN split

ROUT = REPO / "data_R1" / "routing"


def cell_name(ds: str, geom: str, proto: str, dim: int, seed: int) -> str:
    return f"{ds}_{geom}_{proto}_d{dim}_s{seed}"


def run_dir(ds: str, geom: str, proto: str, dim: int, seed: int) -> Path:
    tree, subset = TREES[ds]
    return (REPO / tree / cell_name(ds, geom, proto, dim, seed)
            / ds / f"{subset}_seed{seed}")


def load_split(run: Path, split: str, with_emb: bool = True) -> List[dict]:
    """Queries of one split with their qid and (optionally) their embedding."""
    items = read_jsonl(run / f"queries_{split}.jsonl")
    qids = [l.strip() for l in open(run / f"query_ids_{split}.txt", encoding="utf-8") if l.strip()]
    assert len(items) == len(qids), (len(items), len(qids))
    if with_emb:
        X = np.load(run / f"emb_queries_{split}.npy").astype(np.float32)
        assert X.shape[0] == len(items)
        for it, qid, x in zip(items, qids, X):
            it["qid"] = qid
            it["e_q"] = x
    else:
        for it, qid in zip(items, qids):
            it["qid"] = qid
    return items


def node_meta(run: Path) -> dict:
    """id2name, id2synonyms and node_ids, from the run's own nodes.jsonl."""
    nodes = [json.loads(l) for l in open(run / "nodes.jsonl", encoding="utf-8")]
    id2name = {n["id"]: n.get("name", "") for n in nodes}
    id2syn = {n["id"]: [s for s in (n.get("synonyms") or []) if s] for n in nodes}
    node_ids = [l.strip() for l in open(run / "node_ids.txt", encoding="utf-8") if l.strip()]
    return {"id2name": id2name, "id2syn": id2syn, "node_ids": node_ids}


def stopword_sets(id2name: Dict[str, str], threshold: float = ADAPTIVE_THRESHOLD) -> dict:
    """The two stratification rules of D12, built from this ontology's labels.

    `labels` is every node label of the ontology, which is public information
    about the ontology and contains no query gold answer, so using it does not
    leak the stratum a query belongs to.
    """
    labels = list(id2name.values())
    return {
        "adaptive": make_stopwords("adaptive", labels=labels, threshold=threshold),
        "default": make_stopwords("default"),
        "_adaptive_tokens": sorted(adaptive_stopwords(labels, threshold)),
    }


def layer_maps(run: Path, queries: Sequence[dict], id2name, sws: dict) -> Dict[str, Dict[str, str]]:
    """qid -> stratum, under each stopword rule."""
    out = {}
    for rule in ("adaptive", "default"):
        st = stratify_queries(queries, id2name, "QH", stopwords=sws[rule])
        out[rule] = {qid: s.layer for qid, s in st.items()}
    return out


def answerable_qids(run: Path, queries: Sequence[dict]) -> set:
    """Q-H queries with at least one gold parent inside the indexable universe.

    Under `inductive` the index holds train-split nodes only, so a query whose
    parents are all test nodes cannot be answered by ANY system; T2.15 drops
    those from `inductive_eval`. Reused verbatim here.
    """
    splits = json.loads((run / "splits.json").read_text(encoding="utf-8"))
    test_nodes = set(splits["test"])
    return {q["qid"] for q in queries
            if q.get("type") == "QH" and any(p not in test_nodes for p in (q.get("pos_ids") or []))}


def frame_stopwords(train_texts: Sequence[str], threshold: float = QUERY_FRAME_THRESHOLD) -> set:
    """Tokens occurring in more than `threshold` of the TRAIN split's Q-H texts.

    The Q-H template frame ("what is the parent category of ...") is shared by
    every Q-H query, so its tokens carry no information about the stratum but do
    dilute every token-overlap feature. Removing them is the same adaptive
    mechanism as D12, applied to the train queries instead of the node labels:
    it is estimated once, on train data only, and frozen. No test text and no
    gold answer is involved, and knowing the frame does not tell the router
    anything about the answer -- it only makes the remaining tokens comparable.
    """
    from collections import Counter
    df = Counter()
    n = 0
    for t in train_texts:
        if not t:
            continue
        n += 1
        df.update(tokens(t, drop_stopwords=False))
    if n == 0:
        return set()
    return {tok for tok, c in df.items() if c / n > threshold}
