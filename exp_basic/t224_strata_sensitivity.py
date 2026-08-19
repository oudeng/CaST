#!/usr/bin/env python
"""T2.24 -- is GO's tiny L-zero share an artefact of an HPO-tuned stopword list?

`hyem.eval.stratify.STOPWORDS` was written for HPO: besides the usual function
words it removes "abnormal / abnormality / abnormalities", the scaffolding that
prefixes most HPO labels. GO has its own scaffolding ("regulation of ...",
"... activity", "... binding", "... process"), and it is NOT in that list, so
GO's L-part and L-sub strata may be inflated relative to HPO's by construction.

This script re-stratifies all three ontologies under one ontology-ADAPTIVE
rule: on top of the repo's list, drop every token that occurs in more than
`--freq` of that ontology's node labels. The rule is identical for all three,
so it removes the HPO-specific hand tuning rather than adding GO-specific hand
tuning. Both the default and the adaptive numbers are reported; neither is
claimed to be the "true" one.

Output: reports/phase2/_t224_strata_sensitivity.csv
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import hyem.eval.stratify as S
from hyem.eval.stratify import classify_lexical, load_run, source_label_of
from hyem.io import read_jsonl

RUNS = {
    "hpo": "data_R1/fullscale/_base/hpo/20000_seed{seed}",
    "do": "data_R1/fullscale/_base/do/20000_seed{seed}",
    "go": "data_R1/go/_base/go/60000_seed{seed}",
}


def strat(queries, id2name, extra_stop: set) -> Counter:
    base = set(S.STOPWORDS)
    S.STOPWORDS = base | extra_stop
    try:
        c = Counter()
        for q in queries:
            if q.get("type") != "QH":
                continue
            src = source_label_of(q, id2name)
            gold = [id2name.get(p, "") for p in (q.get("pos_ids") or [])]
            c[classify_lexical(src, gold).layer] += 1
        return c
    finally:
        S.STOPWORDS = base


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="CAST_ROOT/code_HyEm")
    ap.add_argument("--out", default="CAST_ROOT/reports/phase2/_t224_strata_sensitivity.csv")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--freq", type=float, default=0.02,
                    help="drop tokens occurring in more than this fraction of node labels")
    args = ap.parse_args()
    repo = Path(args.repo)

    rows = []
    for ds, tmpl in RUNS.items():
        for seed in args.seeds:
            run = repo / tmpl.format(seed=seed)
            if not run.exists():
                print(f"[skip] {run}")
                continue
            meta = load_run(run)
            id2name = meta["id2name"]
            # ontology-adaptive scaffolding tokens
            n_lab = len(id2name)
            df = Counter()
            for name in id2name.values():
                df.update(S.tokens(name, drop_stopwords=False))
            adaptive = {t for t, c in df.items() if c / max(1, n_lab) > args.freq}
            queries = read_jsonl(run / "queries_test.jsonl")
            for variant, extra in (("default", set()), ("adaptive", adaptive)):
                c = strat(queries, id2name, extra)
                n = sum(c.values())
                for lay in ("L-sub", "L-part", "L-zero"):
                    rows.append({"dataset": ds, "seed": seed, "variant": variant,
                                 "freq_thresh": args.freq if variant == "adaptive" else None,
                                 "n_dropped_tokens": len(adaptive) if variant == "adaptive" else 0,
                                 "dropped_tokens": ";".join(sorted(adaptive)[:40])
                                 if variant == "adaptive" else "",
                                 "layer": lay, "n_qh": n, "count": c[lay],
                                 "share": c[lay] / max(1, n)})
            print(f"[strat] {ds} s{seed}: adaptive drops {len(adaptive)} tokens")
    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    piv = (out.groupby(["dataset", "variant", "layer"])["share"].mean().unstack("layer"))
    print(piv.to_string())
    print(f"[write] {args.out}")


if __name__ == "__main__":
    main()
