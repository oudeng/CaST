#!/usr/bin/env python
"""T13.0a -- export an OWL2Vec* gensim model to a plain .npz.

OWL2Vec* needs gensim 4.3 and an old numpy; this project runs numpy 1.24 under a
different interpreter, and importing one env's extension modules from the other
breaks. So this runs under the OWL2Vec* venv and writes only IRIs and floats,
which any numpy can read.

  <venv>/bin/python exp_basic/t130a_export_kv.py --model <embedding> --out <x.npz>
"""
from __future__ import annotations

import argparse

import numpy as np
from gensim.models import KeyedVectors, Word2Vec

OBO = "http://purl.obolibrary.org/obo/"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    try:
        kv = Word2Vec.load(args.model).wv
    except Exception:
        kv = KeyedVectors.load(args.model, mmap="r")
    keys = [k for k in kv.index_to_key if k.startswith(OBO)]
    M = np.asarray([kv[k] for k in keys], dtype=np.float32)
    np.savez_compressed(args.out, keys=np.array(keys, dtype=object), vectors=M)
    print(f"[export] {len(keys)} OBO IRIs of {len(kv.index_to_key)} keys, dim {M.shape[1]}"
          f" -> {args.out}")


if __name__ == "__main__":
    main()
