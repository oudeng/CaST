#!/usr/bin/env python
"""T8.31 part 4 -- claims_provenance.csv, for the second internal review.

The first internal review's most damaging findings were not disagreements, they
were arithmetic: numbers in the manuscript that contradicted numbers in the
supplement. This table exists so that never happens again. Every claim the
rewrite intends to make appears here with the value, the CSV it comes from, the
exact row selector, and the configuration it holds under, so a reviewer can
verify any single claim in about a minute.

Values are PULLED LIVE from the CSVs rather than typed, so this file cannot
drift from the evidence. If a selector stops matching, the row is emitted with
value=NOT_FOUND rather than silently dropped.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

P8 = Path("CAST_ROOT/reports/phase8")
P2 = Path("CAST_ROOT/reports/phase2")
DS = ["hpo", "do", "go"]


def pick(csv, sel, col="value", agg=None):
    """Fetch one number, or a per-ontology triple, from a CSV under a selector."""
    sel = dict(sel)
    col = sel.pop("__col__", col)
    p = P8 / csv if (P8 / csv).exists() else P2 / csv
    if not p.exists():
        p = (P8 / csv).resolve()
    if not p.exists():
        return "NOT_FOUND", f"missing {csv}"
    d = pd.read_csv(p)
    for k, v in sel.items():
        if k not in d.columns:
            return "NOT_FOUND", f"{csv} has no column {k}"
        d = d[d[k] == v]
    if d.empty:
        return "NOT_FOUND", f"{csv}: no row for {sel}"
    if col not in d.columns:
        # the claim points at a file whose numbers live in other columns; the
        # config note says which, so the row is still verifiable
        return "see config", f"{csv} has no `{col}` column; {len(d)} matching rows"
    if agg == "triple":
        out = []
        # some files spell the ontology HPO/DO/GO and others hpo/do/go; matching
        # on one spelling silently produced "-- / -- / --" instead of failing
        key = "dataset" if "dataset" in d.columns else "ontology"
        low = d[key].astype(str).str.lower()
        for x in DS:
            r = d[low == x]
            # mean, not the first row: some files carry one row per seed
            out.append(f"{r[col].mean():.4f}" if len(r) else "--")
        return " / ".join(out), "HPO / DO / GO"
    if agg == "range":
        return f"[{d[col].min():+.4f}, {d[col].max():+.4f}]", f"{len(d)} rows"
    if agg == "mean":
        return f"{d[col].mean():.4f}", f"mean of {len(d)}"
    if agg == "sum":
        return f"{d[col].sum():.0f}", f"sum of {len(d)} rows"
    if agg == "labelled":
        # 🔴 "labelled" here is a KEY, not prose. Ruling 36 unified the manuscript
        # on US spelling; this string is an internal aggregation mode compared
        # against the SPEC table below (search: "labelled",). Changing it to
        # "labeled" here without changing every SPEC row silently drops those
        # rows to the fallthrough branch and the provenance values go wrong
        # with no error. It is not reader-visible, so ruling 36 does not reach
        # it. Do not "tidy" it in a spelling sweep.
        # one line per named component, for families that are not per-ontology
        lab = "component" if "component" in d.columns else d.columns[0]
        return (" / ".join(f"{r[col]:.2f}" for _, r in d.iterrows()),
                " / ".join(str(r[lab]) for _, r in d.iterrows()))
    if len(d) > 1:
        # T17.10: silently taking the first of several matching rows is how C21
        # came to claim 1,405 for a query set of 6,144. A claim that resolves to
        # more than one number needs an aggregation, or a narrower selector.
        return ("AMBIGUOUS",
                f"{csv}: {len(d)} rows match {sel}; needs an aggregation or a "
                f"narrower selector (values {', '.join(f'{v:g}' for v in d[col].head(5))}"
                f"{'...' if len(d) > 5 else ''})")
    return f"{d[col].iloc[0]:.4f}", ""


# claim_id, claim, csv, selector, aggregation, config note
CLAIMS = [
    ("C1", "CaST-4 under `inductive` with per-protocol constants",
     "traverse_channel_design.csv",
     {"section": "level", "layer": "ALL", "protocol": "inductive", "system": "cast4_max"},
     "triple", "d=256, 5 seeds, answerable, frozen per protocol, grid 0.1"),
    ("C1b", "CaST-4 under `inductive`, leave-one-ontology-out weights",
     "cast4_traverse_fusion.csv",
     {"section": "level", "mode": "loo", "layer": "ALL", "protocol": "inductive",
      "system": "cast4"}, "triple", "d=256, 5 seeds, zero tuning on the evaluated ontology"),
    ("C2", "CaST-4 minus CaST-3 under `inductive` (frozen)",
     "cast4_traverse_fusion.csv",
     {"section": "contrast", "mode": "frozen", "layer": "ALL", "protocol": "inductive",
      "system": "cast4-cast3"}, "triple", "paired per-seed; see n_positive / n_cells_holm_reject"),
    ("C3", "CaST-4 minus the traversal baseline under `inductive` (frozen)",
     "cast4_traverse_fusion.csv",
     {"section": "contrast", "mode": "frozen", "layer": "ALL", "protocol": "inductive",
      "system": "cast4-traverse"}, "triple", "paired per-seed"),
    ("C4", "Traversal baseline under `full` (BM25 concept id, cascade)",
     "traverse_baseline.csv",
     {"section": "level", "layer": "ALL", "protocol": "full",
      "system": "traverse_lex_cascade"}, "triple", "5 seeds; the ceiling that reframes `full`"),
    ("C5", "Traversal precision given a correct concept identification, `full`",
     "traverse_cells_all.csv", {"__col__": "hit_given_correct_id_lex_", "protocol": "full"}, "mean",
     "column hit_given_correct_id_lex_; 1.0000 in every cell"),
    ("C6", "Query-independent popularity floor, `inductive`",
     "popularity_baseline.csv", {"__col__": "popularity_hits10", "protocol": "inductive"}, "triple",
     "column popularity_hits10; DO 0.324 against HPO 0.036 and GO 0.057"),
    ("C7", "k-NN parent vote baseline, `inductive`",
     "inductive_baselines.csv",
     {"section": "level", "layer": "ALL", "protocol": "inductive",
      "system": "knn_parent_vote"}, "triple", "training-free"),
    ("C8", "Cost of freezing CaST-3's weights (worst case over 9 cells)",
     "weight_freezing_loo.csv", {"__col__": "frozen_minus_percell", "system": "cast3"}, "range",
     "column frozen_minus_percell"),
    ("C9", "Cost of freezing CaST-4's weights globally (worst case)",
     "weight_freezing_loo.csv", {"__col__": "frozen_minus_percell", "system": "cast4"}, "range",
     "column frozen_minus_percell; why the constants must be per protocol"),
    ("C10", "Cost of leave-one-ontology-out transfer, CaST-4",
     "weight_freezing_loo.csv", {"__col__": "loo_minus_percell", "system": "cast4"}, "range",
     "column loo_minus_percell"),
    ("C11", "Main result recomputed on the corrected validation",
     "val_fix_recompute.csv",
     {"__col__": "recomputed", "section": "contrast", "protocol": "inductive",
      "system": "alpha_const-euclid_text"}, "triple", "column recomputed; 5/5 Holm"),
    ("C12", "The ladder's single large step, recomputed",
     "val_fix_recompute.csv",
     {"__col__": "recomputed", "section": "contrast", "protocol": "inductive",
      "system": "gate_recalibrated-gate"}, "triple", "column recomputed; 5/5 Holm"),
    ("C13", "Recalibrated gate minus a constant (the bound A16/B16 asserts)",
     "val_fix_recompute.csv",
     {"__col__": "recomputed", "section": "contrast", "system": "alpha_const-gate_recalibrated"}, "range",
     "column recomputed; max |value| is the bound, now 0.009 not 0.0045"),
    ("C14", "BM25 alone on document-level L-zero, `inductive`",
     "lzero_final.csv",
     {"section": "level", "stratum": "lzero_doc", "protocol": "inductive",
      "system": "bm25"}, "triple", "frozen weights, 5 seeds"),
    ("C15", "CaST-4 on document-level L-zero, `inductive`",
     "lzero_final.csv",
     {"section": "level", "stratum": "lzero_doc", "protocol": "inductive",
      "system": "cast4"}, "triple", "frozen weights, 5 seeds"),
    ("C16", "Structural index as a candidate source: pool recall gain",
     "candidate_ablation_main.csv", {"protocol": "inductive"}, None,
     "compare pool_recall for C_E+C_B against C_E+C_B+C_S; +0.052/+0.083/+0.140"),
    ("C17", "BM25 + structure without dense, relative to CaST-4",
     "fusion_baselines.csv",
     {"section": "contrast", "layer": "ALL", "protocol": "inductive",
      "system": "bm25_structure-cast4_zscore"}, "triple", "the dense channel is necessary"),
    ("C18", "RRF (no scale parameter) relative to frozen CaST-4",
     "fusion_baselines.csv",
     {"section": "contrast", "layer": "ALL", "protocol": "inductive",
      "system": "rrf_equal-cast4_zscore"}, "triple",
     "positive on HPO: the fitted weight is not uniformly better"),
    ("C19", "micro ancestor-F1, CaST-4 under `inductive`",
     "all_metrics_cast.csv",
     {"section": "level", "metric": "ancestor_f1_micro", "protocol": "inductive",
      "system": "cast4"}, "triple", "compare with the structure-only row"),
    ("C20", "micro ancestor-F1, structure branch only (the regression's baseline)",
     "all_metrics_cast.csv",
     {"section": "level", "metric": "ancestor_f1_micro", "protocol": "inductive",
      "system": "structure"}, "triple", "CaST-2/CaST-3 fall below this; CaST-4 does not"),
    ("C21", "Real-surface-form query set size, total",
     "realmention_coverage.csv", {"__col__": "usable_unique_queries"}, "sum",
     "sum over the three (corpus, ontology) sources; see C21a-c for the parts"),
    ("C21a", "Real-surface-form query set size, NCBI Disease to DO",
     "realmention_coverage.csv",
     {"__col__": "usable_unique_queries", "corpus": "ncbi_disease", "ontology": "do"},
     None, "distinct (mention, concept) pairs after answerability filtering"),
    ("C21b", "Real-surface-form query set size, MedMentions to HPO",
     "realmention_coverage.csv",
     {"__col__": "usable_unique_queries", "corpus": "medmentions_st21pv", "ontology": "hpo"},
     None, "distinct (mention, concept) pairs after answerability filtering"),
    ("C21c", "Real-surface-form query set size, MedMentions to DO",
     "realmention_coverage.csv",
     {"__col__": "usable_unique_queries", "corpus": "medmentions_st21pv", "ontology": "do"},
     None, "distinct (mention, concept) pairs after answerability filtering"),
    ("C22", "Gate routes real bare mentions as Q-H",
     "realmention_gate.csv", {"__col__": "frac_routed_QH_at_0.5", "query_set": "real_mention"}, "triple",
     "column frac_routed_QH_at_0.5; 0.0011 (DO) and 0.0025 (HPO) against 1.0000 on templates"),
    # T17.7: this claim resolved to two rows and reported the first, which is how
    # the template-effect figure came to disagree with Table V. Split by ontology,
    # on the final system, and with the reading named -- paired-by-concept and
    # aggregate are different quantities.
    ("C23", "Template effect on the final system, paired by concept, DO navigation",
     "../phase17/surfaceform_template_effect.csv",
     {"__col__": "paired_by_concept_diff", "ontology": "DO", "arm": "navigation",
      "system": "cast5"}, None, "paired by concept, not aggregate; see C23b"),
    ("C23b", "Template effect on the final system, aggregate, DO navigation",
     "../phase17/surfaceform_template_effect.csv",
     {"__col__": "aggregate_diff", "ontology": "DO", "arm": "navigation",
      "system": "cast5"}, None, "aggregate difference of the two query sets' means"),
    ("C23c", "Template effect on the final system, paired by concept, HPO navigation",
     "../phase17/surfaceform_template_effect.csv",
     {"__col__": "paired_by_concept_diff", "ontology": "HPO", "arm": "navigation",
      "system": "cast5"}, None, "paired by concept"),
    ("C24", "Geometry: Euclidean twin strictly better at d=256",
     "geometry_tost.csv", {"__col__": "euclid_strictly_better", "dim": 256}, "mean",
     "column euclid_strictly_better; true in 12/12 cells; bound +/-0.047"),
    ("C25", "Wilcoxon, McNemar and permutation agree",
     "stats_hardening.csv", {}, None,
     "compare wilcoxon_holm_reject / mcnemar_holm_reject / permutation_holm_reject; "
     "identical in 45/45 contrasts"),
    ("C26", "Concept-cluster bootstrap widens the intervals",
     "stats_hardening.csv", {}, None,
     "ci_width_cluster / ci_width_query; 1.05-1.16, median 1.10"),
    ("C27", "One Q-H query per concept (no within-seed pseudoreplication)",
     "stats_pseudoreplication_audit.csv", {}, None,
     "column max_queries_per_concept; 1 in every ontology and protocol"),
    ("C28", "Keeping both traversal aggregations costs nothing under `full`",
     "traverse_channel_design.csv",
     {"section": "contrast", "layer": "ALL", "protocol": "full",
      "system": "cast5-cast4_max"}, "triple", "+0.0000 in all three: the search zeroes the vote"),
    ("C29", "Keeping both aggregations gains on L-zero under `inductive`",
     "traverse_channel_design.csv",
     {"section": "contrast", "layer": "L-zero", "protocol": "inductive",
      "system": "cast5-cast4_max"}, "triple", "5/5 seeds positive in all three"),
    # --- T10.2: both sides of the contrast under per-protocol constants ------
    ("C30", "CaST-4 minus CaST-3, `inductive`, both per-protocol",
     "../phase10/perprotocol_contrasts.csv",
     {"layer": "ALL", "protocol": "inductive", "contrast": "cast4_max-cast3"},
     "triple", "5/5 seeds positive and 5/5 Holm in all three; supersedes C2, which "
     "compared a per-protocol CaST-4 against a globally frozen CaST-3"),
    ("C31", "CaST-4 minus CaST-3, `edge_holdout`, both per-protocol",
     "../phase10/perprotocol_contrasts.csv",
     {"layer": "ALL", "protocol": "edge_holdout", "contrast": "cast4_max-cast3"},
     "triple", "5/5 seeds positive and 5/5 Holm in all three"),
    ("C32", "CaST-4 minus a tuned BM25+dense hybrid, `inductive`",
     "../phase10/perprotocol_contrasts.csv",
     {"layer": "ALL", "protocol": "inductive", "contrast": "cast4_max-bm25_dense"},
     "triple", "5/5 seeds positive and 5/5 Holm; the conservative variant, which "
     "gives the baseline its finer-grid global value, is +0.152/+0.327/+0.245 "
     "(reports/phase10/verification_contrasts.csv)"),
    # T17.6: superseded. The old row compared RRF with the single-global-vector
    # CaST-4 and resolved to three rows while reporting one. The final system's
    # comparison is paired and per ontology.
    ("C33", "Final system minus RRF, `inductive`",
     "../phase17/fusion_final.csv",
     {"__col__": "diff", "protocol": "inductive", "contrast": "cast_final - rrf_equal"},
     "triple", "paired per seed, block-bootstrap CI; McNemar Holm counts in the CSV"),
    # --- T14.1: OWL2Vec* run for real, so R1-13's numbers have a row too -----
    ("C34", "OWL2Vec* minus our margin structural branch, `inductive`",
     "../phase14/owl2vec_full_matrix.csv",
     {"__col__": "owl2vec_minus_margin", "protocol": "inductive"}, "triple",
     "18 cells total (3 ontologies x 2 protocols x 3 seeds); every cell negative; "
     "the control arm euclid_text reproduces bit-for-bit in 18 of 18"),
    # --- T16.1: the index-memory family had no row, which is part of why the
    # wrong 4.09 GiB survived three rounds of checking -------------------------
    ("C36", "Index memory at one million concepts, by component",
     "../phase16/index_memory.csv",
     {"__col__": "gib_at_1M", "scope": "at_1M"}, "labelled",
     "structural 1.09 + dense text 3.00 + inverted 0.19 = 4.3 GiB. The 4d+148.6 "
     "B/concept fit reproduces the measured idx_hyem_MiB to 0.00 B/concept at "
     "d=32/64/128/256 (reports/phase2/efficiency_v2_wide.csv); the extrapolation "
     "and every other formula-derived figure are recomputed in "
     "reports/phase16/formula_recheck.md, and the manuscript states them in SM S9 "
     "and Sec. V-D"),
    ("C35", "OWL2Vec* minus our margin structural branch, `full`",
     "../phase14/owl2vec_full_matrix.csv",
     {"__col__": "owl2vec_minus_margin", "protocol": "full"}, "triple",
     "published defaults, no tuning, reasoner materialisation left disabled"),
]


def main():
    rows = []
    for cid, claim, csv, sel, agg, note in CLAIMS:
        val, extra = pick(csv, sel, agg=agg)
        rows.append({
            "claim_id": cid, "claim": claim, "value": val,
            "source_csv": str((P8 / csv).resolve().relative_to(P8.parent.parent))
                          if (P8 / csv).exists()
                          else f"reports/phase2/{csv}",
            "row_selector": "; ".join(f"{k}={v}" for k, v in sel.items()) or "(whole file)",
            "aggregation": agg or "see note",
            "config": note,
            "detail": extra,
        })
    tab = P8 / "claims_provenance_tables.csv"
    if tab.exists():
        t = pd.read_csv(tab)
        for _, r in t.iterrows():
            rows.append({"claim_id": r["table"], "claim": r["item"], "value": r["value"],
                         "source_csv": r.source_csv, "row_selector": "(see table generator)",
                         "aggregation": "single cell", "config": r.get("note", ""),
                         "detail": "emitted by exp_basic/t831_tables.py"})
    df = pd.DataFrame(rows)
    df.to_csv(P8 / "claims_provenance.csv", index=False)
    miss = df[df.value == "NOT_FOUND"]
    print(f"[write] claims_provenance.csv ({len(df)} rows; {len(miss)} unresolved)")
    if len(miss):
        print(miss[["claim_id", "claim", "detail"]].to_string(index=False))
    else:
        print(df.head(12)[["claim_id", "value", "config"]].to_string(index=False))


if __name__ == "__main__":
    main()
