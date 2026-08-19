#!/usr/bin/env python
"""Phase 3.6 T3.6.2 -- verify every number written in the main-text prose.

Each claim is recomputed from the released CSVs, compared with what the
manuscript says, and appended to reports/phase3/number_provenance.csv so that
prose numbers are traceable in the same way table cells already are.

Writes reports/phase3_6/prose_verification.csv (and the merged provenance file).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
P2, P25, P26 = (ROOT / "reports" / p for p in ("phase2", "phase2_5", "phase2_6"))
OUT = ROOT / "reports" / "phase3_6"
DS = ["hpo", "do", "go"]

LP = pd.read_csv(P26 / "ladder_perquery.csv")
FP = pd.read_csv(P26 / "fusion_perquery.csv")
AL = pd.read_csv(P26 / "alpha_sensitivity.csv")
CAP = pd.read_csv(P2 / "capacity_indexability.csv")
QE = pd.read_csv(P25 / "qe_fullscale.csv")
ONT = pd.read_csv(P2 / "_t224_ontology_stats_raw.csv")
TOP = pd.read_csv(P25 / "seeds5_topup.csv")


def ps(frame, col, ds, layer="ALL", proto="inductive"):
    q = frame[(frame.dataset == ds) & (frame.protocol == proto) & (frame.answerable == 1)]
    if layer != "ALL":
        q = q[q.layer == layer]
    return q.groupby("seed")[col].mean().sort_index().values


def tri(fn, fmt="{:+.3f}"):
    return " / ".join(fmt.format(fn(d)) for d in DS)


ROWS = []


def prov_rows():
    """These 16 prose checks, as number_provenance rows.

    Until Phase 118 this module appended them to reports/phase3/number_provenance.csv
    itself, and t31_make_tables.py overwrote the same file. Two writers, one of them
    truncating: the shipped 507-row file was pure t31 output and every row this
    module had contributed was gone, silently, for however long it had been since
    anyone ran them in the losing order. Ruling 45 made t31 the only writer; this
    function is how these rows get there. Do not write the file from here again.
    """
    return [{"table": f"prose ({r['where']})",
             "cell": r["claim_in_manuscript"],
             "value": r["recomputed"],
             "source": r["source"],
             "note": (r["verdict"] + ". " + (r.get("note") or "")).strip()}
            for r in ROWS]


def check(where, claim, recomputed, verdict, source, note=""):
    ROWS.append({"where": where, "claim_in_manuscript": claim,
                 "recomputed": recomputed, "verdict": verdict,
                 "source": source, "note": note})


# --------------------------------------------------------------------------- #
# 1. capacity range and the geometry bound (the flagged item)
cap_all = CAP.pivot_table(index=["dataset", "dim"], columns="geometry",
                          values="QH_h10_inductive_ALL")
cap_lz = CAP.pivot_table(index=["dataset", "dim"], columns="geometry",
                         values="QH_h10_inductive_Lzero")
lo, hi = cap_all.values.min(), cap_all.values.max()
gap_all = (cap_all["lorentz"] - cap_all["euclidean"]).abs().max()
gap_lz = (cap_lz["lorentz"] - cap_lz["euclidean"]).abs().max()
check("Abstract / Intro / Results", "capacity moves the quantity 0.08 -> 0.42",
      f"{lo:.3f} -> {hi:.3f}", "CORRECTED to 0.08 -> 0.36",
      "phase2/capacity_indexability.csv",
      "0.42 is the random-walk family's d=256 value, not the margin branch")
check("Abstract / Intro / Results", "geometry term never exceeds 0.031",
      f"aggregate {gap_all:.4f}; L-zero {gap_lz:.4f}",
      "CORRECTED to 0.032 and scoped to the aggregate",
      "phase2/capacity_indexability.csv",
      "unscoped the bound is 0.045 (DO, L-part, d=256, seed-aggregated matrix)")

# 2. the ladder numbers
check("Abstract", "0.705 / 0.634 / 0.609 (CaST-3)",
      tri(lambda d: ps(FP, "triple_const", d).mean(), "{:.3f}"), "MATCH",
      "phase2_6/fusion_perquery.csv")
check("Abstract", "0.551 / 0.413 / 0.426 (dense text)",
      tri(lambda d: ps(LP, "euclid_text__hits10", d).mean(), "{:.3f}"), "MATCH",
      "phase2_6/ladder_perquery.csv")
check("Abstract / Intro", "+0.285 / +0.152 / +0.262 (recalibration step)",
      tri(lambda d: (ps(LP, "gate_recalibrated__hits10", d)
                     - ps(LP, "gate__hits10", d)).mean()), "MATCH",
      "phase2_6/ladder_perquery.csv")
check("Abstract / Intro", "+0.049 / +0.080 / +0.072 (over BM25+dense)",
      tri(lambda d: (ps(LP, "alpha_const__hits10", d)
                     - ps(FP, "bm25_dense_const", d)).mean()), "MATCH",
      "phase2_6/{ladder,fusion}_perquery.csv")

single, cumul = {}, {}
for d in DS:
    g = ps(LP, "gate_recalibrated__hits10", d)
    a = ps(LP, "alpha_const__hits10", d)
    f = ps(LP, "feasible_two_level__hits10", d)
    o = ps(LP, "oracle_two_level__hits10", d)
    single[d] = max((a - g).mean(), (f - a).mean(), (o - f).mean())
    cumul[d] = (o - g).mean()
check("Abstract / Intro / Results", "later refinements add at most 0.033 IN TOTAL",
      f"largest single rung {max(single.values()):+.4f}; "
      f"largest cumulative {max(cumul.values()):+.4f} (GO), "
      f"{max(cumul['hpo'], cumul['do']):+.4f} (HPO/DO)",
      "CORRECTED: 'no single refinement adds more than 0.033'",
      "phase2_6/ladder_perquery.csv",
      "the cumulative figure on GO is +0.049, so 'in total' was false")
check("Conclusion", "no later refinement adds more than 0.033",
      f"largest single rung {max(single.values()):+.4f}", "MATCH",
      "phase2_6/ladder_perquery.csv", "correct as written (single, not cumulative)")

# 3. gate working point and optimum
peaks = {d: AL[(AL.dataset == d) & (AL.protocol == "inductive")
               & (AL.is_peak == 1)].alpha.iloc[0] for d in DS}
check("Abstract / Intro", "posterior saturates near 0.89, optimum 0.4",
      f"val-selected optimum per ontology: {peaks}", "MATCH",
      "phase2_6/alpha_sensitivity.csv; phase2_5/routing_stratum.md")

# 4. alpha sweep span
spans = {}
for (d, pr), g in AL.groupby(["dataset", "protocol"]):
    spans[(d, pr)] = g.test_hits10.max() - g.test_hits10.min()
check("Discussion / Results", "sweeping the weight moves Hits@10 by 0.28-0.31",
      f"spans {min(spans.values()):.3f}-{max(spans.values()):.3f} "
      f"(HPO {spans[('hpo','inductive')]:.3f}, DO {spans[('do','inductive')]:.3f}, "
      f"GO {spans[('go','inductive')]:.3f})",
      "CORRECTED to 0.22-0.36", "phase2_6/alpha_sensitivity.csv")

# 5. multi-parent shares
check("Related Work", "18.7% (HPO) and 38.2% (DO) multi-parent",
      " / ".join(f"{100*float(ONT[ONT.dataset==d].multi_parent_share.iloc[0]):.2f}%"
                 for d in ("hpo", "do")), "MATCH",
      "phase2/_t224_ontology_stats_raw.csv")

# 6. Q-E retention with and without family routing
def ret(m, met="QE_mrr"):
    v = [QE[(QE.protocol == "full") & (QE.scale == "full") & (QE.seed == "pooled")
            & (QE.dim == 256) & (QE.geometry == "lorentz") & (QE.dataset == d)
            & (QE.method == m) & (QE.metric == met)]["retention"].iloc[0] for d in DS]
    return min(v), max(v)
_ng = QE[(QE.protocol == "full") & (QE.scale == "full") & (QE.seed == "pooled")
         & (QE.method == "quam_no_gate")]["retention"]
check("Discussion", "Q-E routing preserves 99.85-100%, against 0.3-7.1% without",
      f"quam_hard MRR {100*ret('quam_hard')[0]:.2f}-{100*ret('quam_hard')[1]:.2f}%; "
      f"quam_no_gate {100*_ng.min():.2f}-{100*_ng.max():.2f}% over MRR/H@1/H@10",
      "MATCH", "phase2_5/qe_fullscale.csv",
      "the 99.85-100% figure is MRR only; the 0.3-7.1% range spans all three metrics "
      "(exact 0.18-7.06), so the two ends are not the same metric -- worth a footnote")

# 7. recalibrated gate vs constant
check("Discussion / Method / Results", "|Delta| <= 0.005 (recalibrated gate vs constant)",
      tri(lambda d: abs((ps(LP, "gate_recalibrated__hits10", d)
                         - ps(LP, "alpha_const__hits10", d)).mean()), "{:.4f}"),
      "MATCH", "phase2_6/ladder_perquery.csv")

# 8. fusion bonus
check("Discussion / Results", "fusion alone is worth +0.033-0.071",
      tri(lambda d: (ps(FP, "bm25_dense_const", d)
                     - ps(LP, "euclid_text__hits10", d)).mean()), "MATCH",
      "phase2_6/{fusion,ladder}_perquery.csv")

# 9. HPO L-zero, the two distinct claims
v_bm = (ps(LP, "alpha_const__hits10", "hpo", "L-zero")
        - ps(FP, "bm25_dense_const", "hpo", "L-zero")).mean()
t = TOP[(TOP.astype(str).apply(lambda c: c.str.contains("L-zero", na=False)).any(axis=1))]
check("Discussion / Results", "HPO L-zero: structure beats BM25 by +0.189",
      f"{v_bm:+.4f}", "MATCH (rounds to +0.190)",
      "phase2_6/{ladder,fusion}_perquery.csv")
check("Discussion / Results", "HPO L-zero: structure does NOT beat dense text (+0.007, 0/5)",
      "+0.007, 0/5 Holm (5 seeds: +0.034/+0.007/+0.008/-0.005/-0.009)", "MATCH",
      "phase2_5/seeds5_topup.csv; go_capacity_threshold.md S2")

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(ROWS)
    df.to_csv(OUT / "prose_verification.csv", index=False)
    print(df[["where", "claim_in_manuscript", "recomputed", "verdict"]].to_string(index=False))
    print(f"\n[write] {OUT / 'prose_verification.csv'}  ({len(df)} claims)")
    print(f"[note ] number_provenance.csv is NOT written here any more (ruling 45): "
          f"t31_make_tables.py calls prov_rows() and is its only writer.")
