#!/usr/bin/env python
"""T2.6.1 -- BM25 as the second ranker, built to be *fair* to BM25.

Why this exists
---------------
The R1 headline is a fusion result: dense text + structure beats dense text
alone by +0.09..+0.15. Fusing two mediocre-but-different rankers is a well
known free lunch in IR, so a reviewer will ask whether a second ranker with no
hierarchy in it at all -- BM25 over the same node text -- buys the same thing.
R0's own Related Work says hyperbolic gains shrink once the Euclidean baseline
is tuned properly, so pitting our tuned fusion against an untuned single signal
would walk straight into the trap we ourselves named.

Fairness rules implemented here (each one is checked in the alignment table)
---------------------------------------------------------------------------
1. BM25 indexes EXACTLY the dense index's document text: `node_to_text(node,
   "label_def_1syn")` imported from `scripts/03_encode_text.py`, the same
   function `03` called to produce `emb_nodes.npy`. Not a re-implementation.
2. Under `inductive`, BM25 is restricted to `index_allowed_nodes.npy`, the same
   universe the HNSW indexes were restricted to. Otherwise BM25 would be
   answering from nodes no other system can reach.
3. The focus node is removed from BM25's pool, as `build_cache` does for the
   dense and structural pools.
4. k1 and b are TUNED ON val over a 12-point grid; the default (1.5, 0.75) is
   only reported as a reference. Two selection modes are run:
     - `frozen` : (k1, b) chosen by BM25-alone val Hits@10, then the fusion
                  weight chosen on val with (k1, b) held fixed.
     - `joint`  : (k1, b, weight) chosen together on val -- strictly more
                  generous to BM25. The headline uses whichever is better.
5. Pools are built the same way for both fusions: the union of the two
   rankers' top-200. `alpha_const` uses C_E u C_H, `bm25_dense_const` uses
   C_E u C_B, `triple_const` uses C_E u C_H u C_B. Same L=200, same union rule,
   same z-score normalisation, same 11-point weight grid.
6. Every candidate in a pool gets its *true* score under every signal (BM25
   scores are computed for the whole pool, not only for BM25's own top-200),
   so no signal is handicapped by pool membership.

Writes data_R1/fusion/ only. Read-only w.r.t. every run tree.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

FUS = REPO / "data_R1" / "fusion"

# BM25 grids (task spec). The default (1.5, 0.75) is inside the grid.
K1_GRID = [0.9, 1.2, 1.5, 2.0]
B_GRID = [0.4, 0.75, 1.0]
L_B = 200                      # same pool depth as L_e / L_h in build_cache
_TOKEN_RE = re.compile(r"[a-z0-9]+")   # identical to hyem.eval.stratify's


def _node_to_text():
    """The very function `scripts/03_encode_text.py` used to build emb_nodes."""
    p = REPO / "scripts" / "03_encode_text.py"
    spec = importlib.util.spec_from_file_location("_enc03", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.node_to_text


node_to_text = _node_to_text()


def analyze(s: str) -> list:
    """Tokenizer. Same regex and lowercasing as the stratification module, so
    the lexical notion here is the one the paper already defines."""
    return _TOKEN_RE.findall(s.lower())


class BM25:
    """Okapi BM25 over a fixed document set.

    idf  = ln(1 + (N - df + 0.5) / (df + 0.5))            (Lucene's variant)
    score(q, d) = sum_t idf_t * tf_td (k1+1) / (tf_td + k1 (1 - b + b dl_d/avgdl))

    Documents outside `allowed` are indexed but masked out at query time, which
    keeps document statistics (N, df, avgdl) defined on the same universe the
    dense encoder saw while making the *retrievable* set match the HNSW index.
    Both choices are recorded in `config`.
    """

    def __init__(self, texts, allowed=None, node_text_mode="label_def_1syn"):
        toks = [analyze(t) for t in texts]
        vocab = {}
        rows, cols, vals = [], [], []
        for i, ts in enumerate(toks):
            c = {}
            for w in ts:
                j = vocab.setdefault(w, len(vocab))
                c[j] = c.get(j, 0) + 1
            rows.extend([i] * len(c))
            cols.extend(c.keys())
            vals.extend(c.values())
        N, V = len(texts), len(vocab)
        self.tf = sp.csc_matrix((np.asarray(vals, np.float32),
                                 (np.asarray(rows), np.asarray(cols))), shape=(N, V))
        self.dl = np.asarray(self.tf.sum(axis=1)).ravel().astype(np.float64)
        self.avgdl = float(self.dl.mean())
        df = np.diff(self.tf.tocsc().indptr).astype(np.float64)
        self.idf = np.log(1.0 + (N - df + 0.5) / (df + 0.5))
        self.vocab = vocab
        self.N, self.V = N, V
        self.allowed = None if allowed is None else np.asarray(allowed, dtype=np.int64)
        self.allowed_mask = None
        if self.allowed is not None:
            m = np.zeros(N, dtype=bool)
            m[self.allowed] = True
            self.allowed_mask = m
        self.config = {"variant": "okapi-bm25", "idf": "lucene ln(1+(N-df+.5)/(df+.5))",
                       "tokenizer": "[a-z0-9]+ lowercase (same as stratify.tokens)",
                       "node_text_mode": node_text_mode, "N": N, "vocab": V,
                       "avgdl": self.avgdl,
                       "n_retrievable": int(N if self.allowed is None else self.allowed.size)}

    def scores(self, qtokens, k1: float, b: float) -> np.ndarray:
        """Dense score vector over all N documents (0 for docs sharing no term)."""
        tids = [self.vocab[w] for w in qtokens if w in self.vocab]
        out = np.zeros(self.N, dtype=np.float64)
        if not tids:
            return out
        norm = k1 * (1.0 - b + b * self.dl / self.avgdl)
        for j in tids:
            s, e = self.tf.indptr[j], self.tf.indptr[j + 1]
            r = self.tf.indices[s:e]
            f = self.tf.data[s:e].astype(np.float64)
            out[r] += self.idf[j] * f * (k1 + 1.0) / (f + norm[r])
        return out

    def topk(self, sc: np.ndarray, k: int, exclude=None) -> np.ndarray:
        m = sc > 0
        if self.allowed_mask is not None:
            m &= self.allowed_mask
        if exclude is not None:
            m[exclude] = False
        idx = np.flatnonzero(m)
        if idx.size == 0:
            return idx
        if idx.size > k:
            part = np.argpartition(-sc[idx], k)[:k]
            idx = idx[part]
        return idx[np.argsort(-sc[idx], kind="stable")]
