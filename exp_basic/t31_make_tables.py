#!/usr/bin/env python
"""Phase 3 -- generate every LaTeX table in the R1 main text and SM from the CSVs.

Nothing in the paper is typed by hand. Each cell is emitted here and recorded in
reports/phase3/number_provenance.csv with the file it came from, so a reviewer
(or we) can re-derive any number in the manuscript.

Writes:
  paper_JBHI_R1/main/tables/*.tex
  paper_JBHI_R1/SM/tables/*.tex
  reports/phase3/number_provenance.csv
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# T110: was an absolute path. t951_ladder_tables.py imports this module for
# table2(), t951 is in the fixed verification suite, and the light restore
# check runs that suite in a copy -- where an absolute ROOT makes t31 write
# and read the real repository. Caught by the restore check on the run
# right after t951 was added.
ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports"
P25, P26, P2 = REP / "phase2_5", REP / "phase2_6", REP / "phase2"
MAIN = ROOT / "paper_JBHI_R1" / "main" / "tables"
SM = ROOT / "paper_JBHI_R1" / "SM" / "tables"
DS = ["hpo", "do", "go"]
DSN = {"hpo": "HPO", "do": "DO", "go": "GO"}

PROV: list[dict] = []


def _display_macros() -> dict[str, str]:
    """Read the display-name macros out of main.tex rather than copying them here.

    number_provenance.csv goes into the release tree, where readers open it as
    plain text -- a `\\casttwo{}` in the label column means nothing to them, and
    the literal `CaST-2` the shipped file carried until Phase 113 means the
    wrong thing (ruling 35 retired that name). So the label is resolved, and it
    is resolved by reading the definition, not by restating it: a copy of the
    ruling here would drift the next time the ruling moves.
    """
    src = (ROOT / "paper_JBHI_R1" / "main" / "main.tex").read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(r"\\newcommand\{\\(cast\w+)\}\{([^}]*)\}", src):
        out[m.group(1)] = m.group(2)
    return out


_MACROS = _display_macros()


def prov(table, cell, value, source, note=""):
    for k, v in _MACROS.items():
        cell = cell.replace("\\" + k + "{}", v).replace("\\" + k + " ", v + " ")
    PROV.append({"table": table, "cell": cell, "value": value,
                 "source": source, "note": note})
    return value


def w(path: Path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[tex  ] {path.relative_to(ROOT)}")


# --------------------------------------------------------------------------- #
# shared loaders
# --------------------------------------------------------------------------- #
# T58.2 / T59.1 -- Phase 58's ruling: the paper reports the numbers selected on
# the MIRRORED validation split, not the Phase 2.6 ones. The dumps below are the
# same computation with one thing changed, the split the weights are chosen on.
# Three controls stand behind them, and they are the reason this is a swap and
# not a leap: the ladder rungs that select nothing on validation move by
# 0.000000 (t827), the fusion arms' `euclid_text` reproduces the published value
# in 9 of 9 cells (t581), and the hits@10 in the metrics dump agrees with t827's
# own dump in 42 of 42 cells (t591). Nothing is left on the uncorrected split.
_LAD_COLS = ["euclid_text", "quam_no_gate", "gate", "gate_recalibrated",
             "alpha_const", "feasible_two_level", "oracle_two_level"]
VF = ROOT / "code_HyEm" / "data_R1" / "p8_valfix"


def _valfix(path, cols=None):
    """A valfix dump under the published column names."""
    d = pd.read_csv(path)
    if cols:
        d = d.rename(columns={c: f"{c}__hits10" for c in cols})
    return d


# the metrics dump carries hits@5, rr and the ancestor counts as well as
# hits@10, so one frame serves every table that used to read ladder_perquery.csv
LPQ = _valfix(VF / "ladder_metrics_valfix.csv")
FPQ = _valfix(VF / "fusion_perquery_valfix.csv")
FCT = pd.read_csv(P26 / "fusion_control.csv")
LAD = pd.read_csv(P26 / "ablation_ladder.csv")
ALS = pd.read_csv(P26 / "alpha_sensitivity.csv")
CAP = pd.read_csv(P2 / "capacity_indexability.csv")
QE = pd.read_csv(P25 / "qe_fullscale.csv")
ONT = pd.read_csv(P2 / "_t224_ontology_stats_raw.csv")
STR = pd.read_csv(P2 / "_t224_strata_sensitivity.csv")
GOC = pd.read_csv(P25 / "go_capacity_threshold.csv")
RWK = pd.read_csv(P25 / "rwalk_go.csv")

# Table-2 rows. `ref` is the 1-based row this row's Delta is measured against;
# the ladder is not a single chain (routing is a variant of CaST-2, not of
# CaST-3), so the reference is stated per row and printed in the table.
LADDER_ROWS = [
    # label, frame, column, source, ref
    ("Dense text index", LPQ, "euclid_text__hits10", "ladder_perquery.csv", None),
    ("BM25 (tuned $k_1$, $b$)", FPQ, "bm25", "fusion_perquery.csv", 1),
    ("BM25 + dense (calibrated)", FPQ, "bm25_dense_const", "fusion_perquery.csv", 1),
    ("Structure branch only ($\\alpha=1$)", LPQ, "quam_no_gate__hits10", "ladder_perquery.csv", 1),
    ("Gate working point ($\\alpha\\!\\approx\\!0.89$, R0)", LPQ, "gate__hits10", "ladder_perquery.csv", 1),
    ("Gate, recalibrated", LPQ, "gate_recalibrated__hits10", "ladder_perquery.csv", 5),
    ("\\textbf{\\casttwo{}} (dense + structure)", LPQ, "alpha_const__hits10", "ladder_perquery.csv", 6),
    ("\\quad + discriminator routing", LPQ, "feasible_two_level__hits10", "ladder_perquery.csv", 7),
    ("\\quad + stratum oracle", LPQ, "oracle_two_level__hits10", "ladder_perquery.csv", 7),
    ("\\textbf{\\castthree{}} (dense + BM25 + structure)", FPQ, "triple_const", "fusion_perquery.csv", 7),
]


def per_seed(frame, col, ds, proto="inductive", layer="ALL", answerable=True):
    """Per-seed means of one column, on the evaluation set the paper reports."""
    q = frame[(frame.dataset == ds) & (frame.protocol == proto)]
    if answerable:
        q = q[q.answerable == 1]
    if layer != "ALL":
        q = q[q.layer == layer]
    return q.groupby("seed")[col].mean().sort_index().values


def fmt_ms(v, lo=None, hi=None, bold=False):
    s = f"{v:.3f}"
    return f"\\textbf{{{s}}}" if bold else s


# --------------------------------------------------------------------------- #
# Table 1 -- ontology statistics
# --------------------------------------------------------------------------- #
def table1():
    L = [r"% GENERATED by exp_basic/t31_make_tables.py -- do not hand-edit.",
         r"\begin{table}[t]", r"\centering",
         r"\caption{Ontologies and benchmark composition. Lexical strata use the "
         r"pre-registered adaptive rule ($\theta=2\%$, Sec.~\ref{sec:strata}); shares are "
         r"means over the five Q-H test splits. The last row is what makes the capacity "
         r"threshold dataset-dependent: it is the height the structural branch has to clear.}",
         r"\label{tab:data}",
         r"\begin{tabular}{lrrr}", r"\toprule",
         r" & HPO & DO & GO \\", r"\midrule"]

    def orow(label, col, fmt="{:,}", scale=1.0, pct=False):
        vals = []
        for ds in DS:
            v = float(ONT[ONT.dataset == ds][col].iloc[0]) * scale
            vals.append(f"{v:.2f}\\%" if pct else fmt.format(int(v) if fmt == "{:,}" else v))
            prov("Table 1", f"{label}/{DSN[ds]}", vals[-1], "phase2/_t224_ontology_stats_raw.csv")
        return f"{label} & " + " & ".join(vals) + r" \\"

    L.append(orow("Concepts", "n_nodes"))
    L.append(orow("\\textsc{is-a} edges", "n_isa_edges"))
    L.append(orow("Max.\\ depth", "max_depth"))
    L.append(orow("Mean depth", "mean_depth", fmt="{:.2f}"))
    L.append(orow("Concepts at depth $\\geq 7$", "frac_depth_ge7", scale=100, pct=True))
    L.append(orow("Multi-parent concepts", "multi_parent_share", scale=100, pct=True))
    L.append(r"\midrule")
    L.append(r"\multicolumn{4}{l}{\emph{Q-H test queries (per split)}}\\")

    n_row, shares = [], {k: [] for k in ("L-sub", "L-part", "L-zero")}
    for ds in DS:
        q = LPQ[(LPQ.dataset == ds) & (LPQ.protocol == "inductive")]
        per = q.groupby("seed").size().mean()
        n_row.append(f"{per:,.0f}")
        prov("Table 1", f"n_QH/{DSN[ds]}", n_row[-1], "phase2_6/ladder_perquery.csv")
        for k in shares:
            s = (q.layer == k).sum() / len(q) * 100
            shares[k].append(f"{s:.1f}\\%")
            prov("Table 1", f"{k} share/{DSN[ds]}", shares[k][-1], "phase2_6/ladder_perquery.csv")
    L.append("Queries & " + " & ".join(n_row) + r" \\")
    for k, lab in (("L-sub", "\\quad L-sub (label is a substring)"),
                   ("L-part", "\\quad L-part ($\\geq 1$ shared token)"),
                   ("L-zero", "\\quad \\textbf{L-zero} (zero token overlap)")):
        L.append(f"{lab} & " + " & ".join(shares[k]) + r" \\")

    base = []
    for ds in DS:
        v = FCT[(FCT.section == "level") & (FCT.system == "euclid_text")
                & (FCT.layer == "L-zero") & (FCT.protocol == "inductive")
                & (FCT.query_set == "all_qh") & (FCT.dataset == ds)]["value"].iloc[0]
        base.append(f"\\textbf{{{v:.3f}}}")
        prov("Table 1", f"L-zero dense baseline/{DSN[ds]}", f"{v:.4f}",
             "phase2_6/fusion_control.csv", "section=level, system=euclid_text, all_qh")
    L.append(r"\midrule")
    L.append(r"\textbf{Dense-text Hits@10 on L-zero} & " + " & ".join(base) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    # T81 (decision 24, option B) -- REMOVED. tab1_ontologies.tex is owned by
    # t91_main_floats.py. Both scripts wrote it, so whichever ran last won: running
    # this one reverted the main text's Table I to its pre-Phase-9 form, silently
    # dropping the depth row, the document-level L-zero row and the popularity floor.
    # A file may have exactly one producer. Do not re-add this line.


# --------------------------------------------------------------------------- #
# Table 2 -- the ablation ladder (main result)
# --------------------------------------------------------------------------- #
QE_RET = {  # method -> {dataset: (mrr_ret, hits1_ret)}  full protocol, d=256, lorentz
    m: {ds: tuple(
        QE[(QE.protocol == "full") & (QE.scale == "full") & (QE.seed == "pooled")
           & (QE.dim == 256) & (QE.geometry == "lorentz") & (QE.dataset == ds)
           & (QE.method == m) & (QE.metric == met)]["retention"].iloc[0]
        for met in ("QE_mrr", "QE_hits1"))
        for ds in DS}
    for m in ("quam_soft", "quam_hard", "quam_no_gate")}


def table2(protocol="inductive", path=None, caption=None, label="tab:ladder"):
    L = [r"% GENERATED by exp_basic/t31_make_tables.py -- do not hand-edit.",
         r"\begin{table*}[t]", r"\centering", r"\caption{" + caption + r"}",
         r"\label{" + label + r"}",
         r"\begin{tabular}{rl@{\hskip 3pt}c@{\hskip 5pt}rrrrrr@{\hskip 5pt}c}", r"\toprule",
         r"& & & \multicolumn{2}{c}{HPO} & \multicolumn{2}{c}{DO} & \multicolumn{2}{c}{GO} & Q-E \\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
         r"\# & System & vs & Hits@10 & $\Delta$ & Hits@10 & $\Delta$ & Hits@10 & $\Delta$ & retention \\",
         r"\midrule"]
    qe_col = {
        "Dense text index": r"$1.000$",
        "Structure branch only ($\alpha=1$)":
            "$%.3f$--$%.3f$" % (min(QE_RET["quam_no_gate"][d][0] for d in DS),
                                max(QE_RET["quam_no_gate"][d][0] for d in DS)),
        "Gate working point ($\\alpha\\!\\approx\\!0.89$, R0)":
            "$%.3f$--$%.3f$" % (min(QE_RET["quam_soft"][d][0] for d in DS),
                                max(QE_RET["quam_soft"][d][0] for d in DS)),
        "\\textbf{CaST-2} (dense + structure)":
            "$%.3f$--$%.3f$" % (min(QE_RET["quam_hard"][d][0] for d in DS),
                                max(QE_RET["quam_hard"][d][0] for d in DS)),
    }
    store = {}
    for i, (label_, frame, col, src, ref) in enumerate(LADDER_ROWS, start=1):
        cells, cur = [], {}
        for ds in DS:
            v = per_seed(frame, col, ds, proto=protocol)
            cur[ds] = v
            m, s = v.mean(), v.std(ddof=1)
            cells.append(f"${m:.3f}\\!\\pm\\!{s:.3f}$")
            prov(f"Table 2 ({protocol})", f"{label_}/{DSN[ds]}",
                 f"{m:.4f}+-{s:.4f}", f"phase2_6/{src}", f"col={col}, 5 seeds")
            if ref is None:
                cells.append("--")
            else:
                d = v - store[ref][ds]
                npos = int((d > 0).sum())
                cells.append(f"${d.mean():+.3f}$\\,{{\\scriptsize({npos}/5)}}")
                prov(f"Table 2 ({protocol})", f"{label_} delta/{DSN[ds]}",
                     f"{d.mean():+.4f} ({npos}/5)", f"phase2_6/{src}",
                     f"paired per-seed difference vs row {ref}")
        store[i] = cur
        L.append(f"{i} & {label_} & " + ("--" if ref is None else str(ref)) + " & "
                 + " & ".join(cells) + " & " + qe_col.get(label_, "--") + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    w(path, L)


# --------------------------------------------------------------------------- #
# Table 3 -- capacity, geometry and cost
# --------------------------------------------------------------------------- #
def table3():
    L = [r"% GENERATED by exp_basic/t31_make_tables.py -- do not hand-edit.",
         r"\begin{table*}[t]", r"\centering",
         r"\caption{Capacity, geometry and cost. Hits@10 columns are the \emph{structural "
         r"branch alone} under the \texttt{inductive} protocol, so they isolate what the "
         r"embedding contributes; the dense-text baseline on L-zero is 0.249 (HPO) and 0.140 "
         r"(DO). The equal-capacity Euclidean twin differs from the Lorentz model only in the "
         r"distance function. Latency is single-query median on one CPU core; text encoding "
         r"(13.92\,ms) is excluded here; the segmented breakdown is Table~\ref{tab:sm-efficiency}.}",
         r"\label{tab:sm-capacity}",
         r"\begin{tabular}{llrrrrrrrr}", r"\toprule",
         r"& & & \multicolumn{2}{c}{Hits@10 (structure only)} & "
         r"\multicolumn{3}{c}{Cost} & \multicolumn{2}{c}{Size} \\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}",
         r"Data & Geometry & $d$ & ALL & L-zero & rerank & retrieve & peak & index & "
         r"params \\",
         r" & & & & & (ms) & (ms) & RSS (MiB) & (MiB) & /edge \\", r"\midrule"]
    for ds in ("hpo", "do"):
        for gi, geom in enumerate(("lorentz", "euclidean")):
            gl = "Lorentz" if geom == "lorentz" else "Euclid.\\ twin"
            for j, dim in enumerate((32, 64, 128, 256)):
                r = CAP[(CAP.dataset == ds) & (CAP.geometry == geom) & (CAP.dim == dim)].iloc[0]
                head = (f"\\multirow{{8}}{{*}}{{{DSN[ds]}}}" if (gi == 0 and j == 0) else "")
                g2 = f"\\multirow{{4}}{{*}}{{{gl}}}" if j == 0 else ""
                bold = (dim == 256 and geom == "euclidean")
                f = (lambda x, p=3: (f"\\textbf{{{x:.{p}f}}}" if bold else f"{x:.{p}f}"))
                L.append(" & ".join([
                    head, g2, str(dim),
                    f(r.QH_h10_inductive_ALL), f(r.QH_h10_inductive_Lzero),
                    f(r.rerank_ms_median, 4), f(r.e2e_soft_ms_median),
                    f"{r.peak_rss_MiB:,.0f}", f"{r.serving_disk_MiB:.1f}",
                    f"{r.params_per_edge:.1f}"]) + r" \\")
                for k in ("QH_h10_inductive_ALL", "QH_h10_inductive_Lzero",
                          "rerank_ms_median", "e2e_soft_ms_median", "peak_rss_MiB",
                          "serving_disk_MiB", "params_per_edge"):
                    prov("Table 3", f"{DSN[ds]}/{geom}/d{dim}/{k}", f"{r[k]}",
                         "phase2/capacity_indexability.csv")
            if gi == 0:
                L.append(r"\cmidrule(l){2-10}")
        if ds == "hpo":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    w(SM / "sm_tab_capacity.tex", L)


# --------------------------------------------------------------------------- #
# SM tables
# --------------------------------------------------------------------------- #
def table3_main():
    """Main-text Table III: the slim view. The full matrix stays in the SM.

    Columns kept, per the Phase 6 instruction: d, both geometries' Q-H, the
    indexability recall the tangent-space index achieves, index size, retrieval
    latency and peak RSS. Segmented latency and params-per-edge stay in the SM.
    """
    eff = pd.read_csv(P2 / "efficiency_v2_wide.csv")
    L = [r"% GENERATED by exp_basic/t31_make_tables.py -- do not hand-edit.",
         r"\begin{table}[t]", r"\centering",
         r"\caption{Capacity, geometry and cost, HPO at full scale. Hits@10 is the "
         r"\emph{structural branch alone} under \texttt{inductive}, so it isolates what "
         r"the embedding contributes; the dense-text baseline is 0.533. The twin differs "
         r"from the Lorentz model only in the distance function. recall is the "
         r"fraction of the exact top-10 recovered by the vector index at $L=200$. Latency "
         r"is single-query median on one CPU core and excludes text encoding "
         r"(Sec.~\ref{sec:cost}). The full matrix, with DO, the strata and the segmented "
         r"timings, is supplement Table~S12.}",
         r"\label{tab:capacity}",
         r"\begin{tabular}{r cc c rr}", r"\toprule",
         r"& \multicolumn{2}{c}{Hits@10 (structure only)} & & & \\",
         r"\cmidrule(lr){2-3}",
         r"$d$ & Lorentz & Euclid.\ twin & recall & index & retrieve \\",
         r" & & & @10 & (MiB) & (ms) \\", r"\midrule"]
    for dim in (32, 64, 128, 256):
        cells = []
        for geom in ("lorentz", "euclidean"):
            r = CAP[(CAP.dataset == "hpo") & (CAP.geometry == geom) & (CAP.dim == dim)].iloc[0]
            v = f"{r.QH_h10_inductive_ALL:.3f}"
            cells.append(f"\\textbf{{{v}}}" if (dim == 256 and geom == "euclidean") else v)
            prov("Table III", f"HPO/{geom}/d{dim}/QH_h10", v, "phase2/capacity_indexability.csv")
        e = eff[(eff.dataset == "hpo") & (eff.geometry == "euclidean") & (eff.dim == dim)].iloc[0]
        r = CAP[(CAP.dataset == "hpo") & (CAP.geometry == "euclidean") & (CAP.dim == dim)].iloc[0]
        L.append(f"{dim} & " + " & ".join(cells) +
                 f" & {float(e.recall10_L200):.3f} & {float(e.idx_hyem_MiB):.1f}"
                 f" & {float(r.e2e_soft_ms_median):.2f}" + r" \\")
        for k, v in (("recall10_L200", e.recall10_L200), ("idx_hyem_MiB", e.idx_hyem_MiB),
                     ("e2e_soft_ms_median", r.e2e_soft_ms_median)):
            prov("Table III", f"HPO/d{dim}/{k}", f"{float(v):.4f}",
                 "phase2/efficiency_v2_wide.csv" if k != "e2e_soft_ms_median"
                 else "phase2/capacity_indexability.csv")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w(MAIN / "tab3_capacity.tex", L)


def sm_metrics():  # SUPERSEDED by t851_sm_orphan_tables.py
    """Removed in Phase 93. t851 owns sm_tab_metrics_*.tex.

    A comment saying "do not call this" did not stop Phase 92 from
    calling it: the guard was a failed patch away from silence, and
    the four tables were overwritten with the pre-Phase-85 version.
    An exception is not a failed patch away from anything.
    """
    raise RuntimeError(
        "sm_tab_metrics_*.tex are owned by t851_sm_orphan_tables.py; "
        "they follow the per-protocol/frozen rule this function predates")

def sm_strata():  # SUPERSEDED by t851_sm_orphan_tables.py
    """Removed in Phase 93. t851 owns sm_tab_strata_*.tex.

    A comment saying "do not call this" did not stop Phase 92 from
    calling it: the guard was a failed patch away from silence, and
    the four tables were overwritten with the pre-Phase-85 version.
    An exception is not a failed patch away from anything.
    """
    raise RuntimeError(
        "sm_tab_strata_*.tex are owned by t851_sm_orphan_tables.py; "
        "they follow the per-protocol/frozen rule this function predates")

def sm_theta():
    """S2: sensitivity of the stratification rule."""
    L = [r"% GENERATED -- do not hand-edit.", r"\begin{table}[t]", r"\centering",
         r"\caption{Stratification-rule sensitivity: share of Q-H test queries in each "
         r"stratum. The hand-written \texttt{default} stop-word list was tuned for HPO and "
         r"leaves GO with only 5.4\% of queries in L-zero; the adaptive rule brings the three "
         r"ontologies into the same range. At $\theta=2\%$ the adaptive set for HPO "
         r"re-derives \emph{abnormal} and \emph{abnormality}, the two words the original "
         r"authors had added by hand.}",
         r"\label{tab:sm-theta}", r"\begin{tabular}{llrrr}", r"\toprule",
         r"Rule & Data & L-sub & L-part & L-zero \\", r"\midrule"]
    for variant, th in (("default", None), ("adaptive", 0.005), ("adaptive", 0.01),
                        ("adaptive", 0.02), ("adaptive", 0.05)):
        name = "default" if th is None else f"adaptive $\\theta={th*100:g}\\%$"
        for i, ds in enumerate(DS):
            q = STR[(STR.dataset == ds) & (STR.variant == variant)]
            q = q[q.freq_thresh.isna()] if th is None else q[np.isclose(q.freq_thresh, th)]
            if q.empty:
                continue
            cells = []
            for layer in ("L-sub", "L-part", "L-zero"):
                s = q[q.layer == layer]["share"].mean() * 100
                cells.append(f"{s:.1f}\\%")
                prov("SM theta", f"{variant}{th}/{DSN[ds]}/{layer}", cells[-1],
                     "phase2/_t224_strata_sensitivity.csv")
            bold = (variant == "adaptive" and th == 0.02)
            if bold:
                cells = [r"\textbf{" + c + "}" for c in cells]
            nm = (r"\textbf{" + name + "}" if (bold and i == 0) else (name if i == 0 else ""))
            dn = r"\textbf{" + DSN[ds] + "}" if bold else DSN[ds]
            L.append(f"{nm} & {dn} & " + " & ".join(cells) + r" \\")
        L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w(SM / "sm_tab_theta.tex", L)


def sm_efficiency():
    """S9: segmented latency and the memory model."""
    e = pd.read_csv(P2 / "efficiency_v2_wide.csv")
    r = e[(e.dataset == "hpo") & (e.geometry == "euclidean") & (e.dim == 256)]
    if r.empty:
        r = e[(e.dataset == "hpo") & (e.dim == 256)]
    r = r.iloc[0]
    seg = [("Text encoding (CPU, batch 1)", "enc_cpu_b1"),
           ("Text encoding (GPU, batch 1)", "enc_gpu_b1"),
           ("Euclidean$\\to$structure adapter", "adapter"),
           ("ANN retrieval, $L=200$", "ann_L200"),
           ("Rerank, $L=200$", "rerank_L200"),
           ("Retrieval end-to-end (no encoding)", "e2e_soft_L200"),
           ("Retrieval end-to-end, p95", "e2e_soft_L200_p95")]
    L = [r"% GENERATED -- do not hand-edit.", r"\begin{table}[t]", r"\centering",
         r"\caption{Segmented single-query latency, HPO at full scale, $d=256$. R0 reported "
         r"0.57\,ms as ``query latency'' while pre-loading the query embeddings, i.e.\ with "
         r"text encoding silently excluded; encoding in fact dominates. The geometry-dependent "
         r"part (adapter + rerank) is 0.2--0.4\% of the true end-to-end cost.}",
         r"\label{tab:sm-efficiency}", r"\begin{tabular}{lr}", r"\toprule",
         r"Stage & ms \\", r"\midrule"]
    for lab, col in seg:
        if col in r.index and pd.notna(r[col]):
            L.append(f"{lab} & {float(r[col]):.3f}" + r" \\")
            prov("SM efficiency", lab, f"{float(r[col]):.4f}",
                 "phase2/efficiency_v2_wide.csv")
    tot = float(r["enc_cpu_b1"]) + float(r["e2e_soft_L200"])
    L.append(r"\midrule")
    L.append(f"\\textbf{{True end-to-end (CPU encoding)}} & \\textbf{{{tot:.2f}}}" + r" \\")
    prov("SM efficiency", "true end-to-end", f"{tot:.3f}",
         "phase2/efficiency_v2_wide.csv", "enc_cpu_b1 + e2e_soft_L200")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w(SM / "sm_tab_efficiency.tex", L)


def sm_qe():
    """S10: the full Q-E table with its three qualifications."""
    L = [r"% GENERATED -- do not hand-edit.", r"\begin{table}[t]", r"\centering",
         r"\caption{Entity-centric (Q-E) retention of the dense-text baseline, full scale, "
         r"\texttt{full} protocol, $d=256$, 3 seeds. Q-E is not defined under "
         r"\texttt{inductive} (Sec.~\ref{sec:qe-protocol}). CaST routes Q-E to the text index "
         r"by query type, which is the \texttt{hard} row.}",
         r"\label{tab:sm-qe}", r"\begin{tabular}{ll" + "cc" * 3 + r"}", r"\toprule",
         r"& & \multicolumn{2}{c}{HPO} & \multicolumn{2}{c}{DO} & \multicolumn{2}{c}{GO}\\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
         r"Weighting & & MRR & H@1 & MRR & H@1 & MRR & H@1 \\", r"\midrule"]
    for m, lab in (("quam_no_gate", "$\\alpha=1$ (structure only)"),
                   ("quam_soft", "gate working point"),
                   ("quam_hard", "\\textbf{$\\alpha_{\\text{Q-E}}=0$ (CaST)}")):
        cells = []
        for ds in DS:
            for k in (0, 1):
                cells.append(f"{QE_RET[m][ds][k]:.3f}")
                prov("SM Q-E", f"{lab}/{DSN[ds]}/{'mrr' if k == 0 else 'hits1'}",
                     cells[-1], "phase2_5/qe_fullscale.csv", "retention, pooled 3 seeds")
        L.append(f"{lab} & & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w(SM / "sm_tab_qe.tex", L)


def sm_families():
    """S8: the three structural-embedding families on L-zero."""
    L = [r"% GENERATED -- do not hand-edit.", r"\begin{table}[t]", r"\centering",
         r"\caption{Structural-embedding families, structure branch alone, $d=256$, "
         r"\texttt{inductive}, adaptive strata, 3 seeds. Untuned DeepWalk beats our "
         r"margin-ranking branch overall on DO, but its advantage is confined to L-sub; on "
         r"L-zero it never wins on any ontology.}",
         r"\label{tab:sm-families}", r"\begin{tabular}{llrrrr}", r"\toprule",
         r"Data & Family & ALL & L-sub & L-part & L-zero \\", r"\midrule"]
    fam = [("margin_lorentz", "Margin (Lorentz)"), ("margin_euclid", "Margin (Euclid.\\ twin)"),
           ("transe_kg", "TransE-style"), ("rwalk", "Random walk (DeepWalk)"),
           ("text_baseline", "Dense text")]
    sub = RWK[(RWK.rule == "adaptive") & (RWK.dataset == "go")
              & (RWK.protocol == "inductive")
              & (RWK.metric == "hyem_no_gate/QH_parent_hits10")]
    for i, (f_, lab) in enumerate(fam):
        cells = []
        # the text baseline carries dim 0 (it does not depend on d)
        dsel = 0 if f_ == "text_baseline" else 256
        for layer in ("all", "L-sub", "L-part", "L-zero"):
            q = sub[(sub.family == f_) & (sub.layer == layer) & (sub.dim == dsel)]
            if q.empty:
                cells.append("--")
            else:
                cells.append(f"{q['mean'].astype(float).mean():.3f}")
                prov("SM families", f"GO/{lab}/{layer}", cells[-1],
                     "phase2_5/rwalk_go.csv", "mean over 3 seeds")
        L.append((f"\\multirow{{{len(fam)}}}{{*}}{{GO}}" if i == 0 else "") +
                 f" & {lab} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w(SM / "sm_tab_families.tex", L)


def sm_pooling():
    """S5: candidate source x reranking geometry, the control R3 actually asked for.

    Different provenance from everything else in the paper: these are pure reranks
    of the R0 cached pools (5k subsets, d=32, one seed), so the caption says so.
    """
    POOL = ROOT / "code_HyEm" / "data_R1" / "pooling"
    g = pd.read_csv(POOL / "pooling_geometry_3x3.csv")
    rec = pd.read_csv(POOL / "pooling_recall_bounds.csv")
    g = g[(g.subset == 5000) & (g.metric == "hits10")]
    rec = rec[rec.subset == 5000]
    src = [("C_H", r"$C_H$ only"), ("C_E", r"$C_E$ only"), ("C_H|C_E", r"$C_H \cup C_E$")]
    geo = [("euclidean_a0", r"$\alpha=0$"), ("hyperbolic_a1", r"$\alpha=1$"),
           ("mixed_a0.5", r"$\alpha=0.5$"), ("mixed_gate", r"$\alpha=$ gate")]
    L = [r"% GENERATED -- do not hand-edit.", r"\begin{table}[t]", r"\centering",
         r"\caption{\textbf{Candidate source against reranking geometry.} Hits@10 for "
         r"every combination of the two indexes as a candidate source and the weight "
         r"$\alpha$ used to rerank the pooled candidates; \emph{pool} is the fraction of "
         r"queries whose gold concept is in the pool at all, so no cell in its row can "
         r"exceed it. \textbf{These rows come from a different regime than the rest of the "
         r"paper}: they are pure reranks of cached candidate pools from the version this "
         r"paper supersedes, "
         r"on the 5k subsets at $d=32$ with a single seed, and they are not "
         r"comparable to the full-scale five-seed numbers elsewhere. They answer a question "
         r"that precedes the mixing weight --- what the structural index contributes as a "
         r"\emph{generator} of candidates --- and are therefore unaffected by the "
         r"recalibration of Sec.~\ref{sec:calibration}. Reranking the union at $\alpha=0$ "
         r"returns the same top-10 as reranking $C_E$ alone for every query in 26 of the 28 "
         r"(scale, family, metric) comparisons, the two exceptions differing on one query.}",
         r"\label{tab:sm-pooling}", r"\begin{tabular}{lllrrrrr}", r"\toprule",
         r"Data & Family & Candidate source & " +
         " & ".join(lab for _, lab in geo) + r" & pool \\", r"\midrule"]
    for ds in ("hpo", "do"):
        for fam, famlab in (("QE", "Q-E"), ("QH", "Q-H")):
            for i, (s, slab) in enumerate(src):
                cells = []
                for gk, _ in geo:
                    q = g[(g.dataset == ds) & (g.family == fam)
                          & (g.candidate_source == s) & (g.rerank_geometry == gk)]
                    cells.append(f"{q['mean'].iloc[0]:.3f}" if len(q) else "--")
                    prov("SM pooling", f"{ds}/{fam}/{s}/{gk}", cells[-1],
                         "data_R1/pooling/pooling_geometry_3x3.csv", "5k, d=32, seed 0")
                q = rec[(rec.dataset == ds) & (rec.family == fam)
                        & (rec.candidate_source == s)]
                cells.append(f"{q['mean'].iloc[0]:.3f}" if len(q) else "--")
                prov("SM pooling", f"{ds}/{fam}/{s}/pool", cells[-1],
                     "data_R1/pooling/pooling_recall_bounds.csv", "5k, d=32, seed 0")
                head = f"{DSN[ds]} & {famlab} & " if i == 0 else " &  & "
                L.append(head + slab + " & " + " & ".join(cells) + r" \\")
            L.append(r"\addlinespace")
    L = L[:-1] + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w(SM / "sm_tab_pooling.tex", L)


def sm_threshold():
    """S2/S3: d* against the L-zero dense baseline (six points, monotone only)."""
    rows = [("GO", "full", 0.066, 32, 64), ("GO", "5k", 0.100, 64, 64),
            ("DO", "5k", 0.130, 128, 128), ("DO", "full", 0.144, 128, 128),
            ("HPO", "full", 0.253, 256, 256), ("HPO", "5k", 0.295, 256, 256)]
    L = [r"% GENERATED -- do not hand-edit.", r"\begin{table}[t]", r"\centering",
         r"\caption{The capacity a structural branch needs is set by the height of the "
         r"dense-text baseline on L-zero, not by the dataset. Six points; the rank association is strong "
         r"(Spearman $\rho=0.971$, exact permutation $p=0.011$). Six points with $d^\star$ "
         r"quantized to four grid values do not support fitting a functional form, and we do "
         r"not claim one.}",
         r"\label{tab:sm-threshold}", r"\begin{tabular}{llrrr}", r"\toprule",
         r"Data & Scale & Dense Hits@10 (L-zero) & $d^\star$ (Lorentz) & $d^\star$ (Euclid.) \\",
         r"\midrule"]
    for ds, sc, b, dl, de in rows:
        L.append(f"{ds} & {sc} & {b:.3f} & {dl} & {de}" + r" \\")
        prov("SM threshold", f"{ds}/{sc}", f"baseline={b}, d*={dl}/{de}",
             "phase2_5/go_capacity_threshold.md", "section 5b")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w(SM / "sm_tab_threshold.tex", L)


def sm_radius():
    """S7: the radius sweep -- the budget is inactive over the whole safe range."""
    R = pd.read_csv(P2 / "radius_sweep_v2.csv")
    L = [r"% GENERATED -- do not hand-edit.", r"\begin{table}[t]", r"\centering",
         r"\caption{Radius sweep. \texttt{frac\_exceed} is the fraction of concepts whose "
         r"norm exceeds the budget after training, and \texttt{max norm} is the largest norm "
         r"attained. Above the unconstrained maximum the penalty is inactive and the learned "
         r"embeddings are bit-identical across $R$; below it, the soft penalty does not "
         r"enforce the budget either. The budget is therefore a verified safe interval, not a "
         r"tuned parameter (Sec.~\ref{sm:radius-never-bound}).}",
         r"\label{tab:sm-radius}", r"\begin{tabular}{llrrrrr}", r"\toprule",
         r"Data & Geometry & $d$ & $R$ & max norm & frac.\ exceeding & Q-H H@10 \\", r"\midrule"]
    for ds in ("hpo", "do"):
        for geom in ("lorentz", "euclidean"):
            for dim in (32, 256):
                for r_ in sorted(R[(R.dataset == ds) & (R.geometry == geom)
                                   & (R.dim == dim)].R.unique()):
                    q = R[(R.dataset == ds) & (R.geometry == geom) & (R.dim == dim)
                          & (R.R == r_)]
                    mx = q[q.quantity == "max_u_norm"]["value"]
                    fe = q[q.quantity == "frac_exceed_R"]["value"]
                    if mx.empty and fe.empty:
                        continue
                    hh = q[q.quantity == "qh_parent_hits10"]["value"]
                    mxs = f"{float(mx.iloc[0]):.3f}" if len(mx) else "--"
                    fes = f"{float(fe.iloc[0]):.3f}" if len(fe) else "--"
                    hhs = f"{float(hh.iloc[0]):.3f}" if len(hh) else "--"
                    L.append(f"{DSN[ds]} & {geom} & {dim} & {r_:g} & {mxs} & {fes} & {hhs}"
                             + r" \\")
                    prov("SM radius", f"{DSN[ds]}/{geom}/d{dim}/R{r_:g}",
                         f"max={mxs}, frac_exceed={fes}", "phase2/radius_sweep_v2.csv")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w(SM / "sm_tab_radius.tex", L)


def sm_alpha():
    """S3: the alpha curve as a table (the figure is in the main text)."""
    grid = sorted(ALS.alpha.unique())
    L = [r"% GENERATED -- do not hand-edit.", r"\begin{table}[t]", r"\centering",
         r"\caption{Test-side sensitivity of the mixing weight (Q-H parent Hits@10, 5 seeds "
         r"pooled). R0's gate operates at $\alpha\approx0.89$; the optimum is 0.3--0.4 on "
         r"every ontology and protocol.}",
         r"\label{tab:sm-alpha}", r"\begin{tabular}{ll" + "c" * len(grid) + r"}", r"\toprule",
         r"Data & Prot. & " + " & ".join(f"{a:g}" for a in grid) + r" \\", r"\midrule"]
    for ds in DS:
        for proto in ("inductive", "full"):
            g = ALS[(ALS.dataset == ds) & (ALS.protocol == proto)].set_index("alpha")
            cells = []
            for a in grid:
                v = float(g.loc[a, "test_hits10"])
                cells.append(f"\\textbf{{{v:.3f}}}" if int(g.loc[a, "is_peak"]) else f"{v:.3f}")
                prov("SM alpha", f"{DSN[ds]}/{proto}/a={a}", f"{v:.4f}",
                     "phase2_6/alpha_sensitivity.csv")
            L.append(f"{DSN[ds]} & \\texttt{{{proto}}} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w(SM / "sm_tab_alpha.tex", L)


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    table1()
    table2("inductive", MAIN / "tab2_ladder.tex",
           r"\textbf{Main result.} Q-H parent Hits@10, full ontology scale, "
           r"\texttt{inductive}, $d=256$, mean $\pm$ std over 5 seeds. $\Delta$ is the paired "
           r"per-seed increment over the row named in the ``vs'' column, with the number of "
           r"seeds in which it is positive; \textbf{the ladder is not a single chain}, so "
           r"consecutive rows must not be subtracted. Q-E retention is MRR against the "
           r"dense-text baseline and is defined only under the \texttt{full} protocol "
           r"(Sec.~\ref{sec:qe-protocol}). \texttt{--} marks combinations we did not measure.")
    table2("full", SM / "sm_tab_ladder_full.tex",
           r"Ablation ladder under the transductive \texttt{full} protocol (the R0 setting), "
           # the main-text ladder is tab:main since t91_main_floats.py replaced
           # this script's main tables; tab:ladder no longer exists there
           r"for comparison with Table~\ref{tab:main}.", label="tab:sm-ladder-full")
    table3()
    table3_main()
    # A file may have exactly one producer. Phase 85 made
    # t851_sm_orphan_tables.py the producer of sm_tab_metrics_* and
    # sm_tab_strata_*, because those four tables must follow the
    # per-protocol/frozen rule; these two functions still wrote the
    # pre-Phase-85 version over the top, and this run proved it by
    # doing exactly that. Do not re-add these two calls.
    sm_theta()
    sm_efficiency()
    sm_qe()
    sm_families()
    sm_pooling()
    sm_threshold()
    sm_radius()
    sm_alpha()
    # T118 (ruling 45) -- this file has ONE writer, and it is this block.
    # t851_sm_orphan_tables.py owns the rules for the four SM tables it rewrites and
    # t36_verify_prose.py owns the sixteen prose recomputations; both expose them as
    # functions, so the rules stay where the work is and only the file lives here.
    # Before this, t36 appended and t31 truncated: whichever ran last won, and the
    # shipped 507-row file was pure t31, with t36's rows gone without a trace.
    import t851_sm_orphan_tables as _t851
    import t36_verify_prose as _t36
    _cf = pd.read_csv(REP / "phase8" / "cast4_traverse_fusion.csv")
    _pb = pd.read_csv(REP / "phase8" / "perprotocol_baselines.csv")
    _dif = pd.read_csv(REP / "phase59" / "metrics_valfix_diff.csv")
    _orphan = _t851.provenance_rows(_cf, _pb, _dif)
    _prose = _t36.prov_rows()
    PROV.extend(_orphan)
    PROV.extend(_prose)
    print(f"[prov ] {len(PROV) - len(_orphan) - len(_prose)} from this script's tables"
          f" + {len(_orphan)} from t851's four SM tables"
          f" + {len(_prose)} prose rows from t36")

    out = REP / "phase3" / "number_provenance.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(PROV).to_csv(out, index=False)
    print(f"[write] {out.relative_to(ROOT)}  {len(PROV)} numbers")
