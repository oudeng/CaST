#!/usr/bin/env python
"""Phase 9 -- the five main-text tables and the data behind the two figures.

Everything is read from reports/phase8/*.csv; no number is typed here (iron
rule 2). Each table also emits its source rows to
rewrite_package/data/main_tables/*.csv so the rewrite can quote a value and the
next reviewer can check it in one step.

  Table I    ontologies, four strata, and the query-independent floor
  Table II   the two tasks, and the traversal ceiling under `full`
  Table III  main result: every baseline and CaST-2/3/4, both exposure-controlled
             protocols, with stratum columns
  Table IV   weights: per-protocol constants, freezing cost, LOO transfer, RRF
  Table V    real mentions: coverage funnel, template effect, and the gate

Figures are drawn by t92_main_figs.py; this script writes their input CSVs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t251_common import REPO
from t255_seeds5_routing import run_of

import json as _json
# T76.6 -- these were server absolute paths. Decision 19 publishes the repository,
# and README section 11 forbids shipping a server path, username or credential.
# Paths are inputs, so the acceptance test is that every generated artefact is
# byte-identical to the run before this edit.
ROOT = REPO.parent            # REPO is code_HyEm/; the repository root is its parent
FINAL = _json.loads((ROOT / "FINAL_CONFIG.json").read_text())
FINAL_SYS = "cast5"          # the column name the result CSVs use
FINAL_HASH = FINAL["configuration_hash"]

P8 = ROOT / "reports" / "phase8"
P17 = ROOT / "reports" / "phase17"
P10 = ROOT / "reports" / "phase10"
TAB = ROOT / "paper_JBHI_R1" / "main" / "tables"
SRC = ROOT / "rewrite_package" / "data" / "main_tables"
DS = ["hpo", "do", "go"]
DSN = {"hpo": "HPO", "do": "DO", "go": "GO"}


def w(path: Path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write] {path.name}")


def dump(name, df):
    SRC.mkdir(parents=True, exist_ok=True)
    df.to_csv(SRC / f"{name}.csv", index=False)


def lev(d, **kw):
    x = d[d.section == "level"] if "section" in d.columns else d
    for k, v in kw.items():
        x = x[x[k] == v]
    return x


def val(d, system, ds, col="value"):
    r = d[(d.system == system) & (d.dataset == ds)]
    return float(r[col].iloc[0]) if len(r) else np.nan


def f3(v):
    return "--" if (v is None or (isinstance(v, float) and np.isnan(v))) else f"{v:.3f}"


# --------------------------------------------------------------------------- #
def table1():
    pop = pd.read_csv(P8 / "popularity_baseline.csv")
    sz = pd.read_csv(P8 / "lzero_sizes.csv")
    szi = sz[sz.protocol == "inductive"].set_index("dataset")
    st = {}
    for ds in DS:
        run = run_of(ds, "full", 0, 0)
        s = json.loads((run / "stats.json").read_text())
        par = json.loads((run / "parents.json").read_text())
        n = np.array([len(v) for v in par.values()])
        st[ds] = dict(n_nodes=s["n_nodes"], n_edges=s["n_edges"],
                      depth=s["max_depth"], multi=100 * float((n > 1).mean()))
    P = pop[pop.protocol == "inductive"].groupby("dataset").popularity_hits10.mean()
    # stratum shares: L-sub / L-part come from the published three-way split
    fc = pd.read_csv(ROOT / "reports" / "phase2_6" / "fusion_control.csv")
    fc = fc[(fc.section == "level") & (fc.system == "euclid_text")
            & (fc.protocol == "inductive") & (fc.query_set == "inductive_eval")]
    tot = {d: float(fc[(fc.dataset == d) & (fc.layer == "ALL")].n.iloc[0]) for d in DS}
    share = {d: {L: float(fc[(fc.dataset == d) & (fc.layer == L)].n.iloc[0]) / tot[d]
                 for L in ("L-sub", "L-part", "L-zero")} for d in DS}

    # T76.7 -- this row existed in the pre-Phase-9 Table I and was dropped when the
    # table moved from t31_make_tables.py to this script. The response letter's R2-4
    # still cites it ("none of the 56% of HPO concepts that lie deeper (Table I)"),
    # so deleting it silently made a live citation point at nothing. Restored from the
    # same R1 pinned releases the rest of the table uses; measured page-neutral.
    dep = pd.read_csv(ROOT / "reports" / "phase2" / "_t224_ontology_stats_raw.csv")
    dep = {r.dataset: float(r.frac_depth_ge7) for r in dep.itertuples()}

    rows = [("Concepts", lambda d: f"{st[d]['n_nodes']:,}"),
            (r"\textsc{is-a} edges", lambda d: f"{st[d]['n_edges']:,}"),
            ("Maximum depth", lambda d: f"{st[d]['depth']}"),
            (r"Concepts at depth $\geq 7$", lambda d: f"{100*dep[d]:.2f}\\%"),
            ("Multi-parent concepts", lambda d: f"{st[d]['multi']:.1f}\\%"),
            (r"\midrule", None),
            ("L-sub", lambda d: f"{100*share[d]['L-sub']:.1f}\\%"),
            ("L-part", lambda d: f"{100*share[d]['L-part']:.1f}\\%"),
            ("L-zero (parent label)", lambda d: f"{100*szi.loc[d,'lzero_label_share']:.1f}\\%"),
            ("L-zero (parent document)", lambda d: f"{100*szi.loc[d,'lzero_doc_share']:.1f}\\%"),
            (r"\midrule", None),
            (r"\textbf{Popularity floor}, Hits@10",
             lambda d: f"\\textbf{{{P[d]:.3f}}}")]
    L = [r"% GENERATED by exp_basic/t91_main_floats.py -- do not hand-edit.",
         r"\begin{table}[t]", r"\centering",
         r"\caption{\textbf{Ontologies, lexical strata and the floor every number must be "
         r"read against.} Strata are shares of the answerable taxonomy-navigation test "
         r"queries, pooled over five seeds, under the adaptive rule "
         r"($\theta=2\%$). L-zero is given under both definitions: zero content-token "
         r"overlap with any gold parent's \emph{label}, and with the full indexed "
         r"\emph{document}. \emph{Popularity} returns the ten most frequent parents of the "
         r"observable graph for every query, ignoring the query.}",
         r"\label{tab:data}", r"\begin{tabular}{lrrr}", r"\toprule",
         r"& HPO & DO & GO \\", r"\midrule"]
    for name, f in rows:
        L.append(name if f is None else (f"{name} & " + " & ".join(f(d) for d in DS) + r" \\"))
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w(TAB / "tab1_ontologies.tex", L)
    dump("table1_ontologies", pd.DataFrame([
        {"ontology": DSN[d], "concepts": st[d]["n_nodes"], "edges": st[d]["n_edges"],
         "max_depth": st[d]["depth"], "multi_parent_pct": round(st[d]["multi"], 2),
         "L_sub": round(share[d]["L-sub"], 4), "L_part": round(share[d]["L-part"], 4),
         "L_zero_label": round(float(szi.loc[d, "lzero_label_share"]), 4),
         "L_zero_doc": round(float(szi.loc[d, "lzero_doc_share"]), 4),
         "popularity_floor": round(float(P[d]), 4)} for d in DS]))


def table2():
    tc = pd.read_csv(P8 / "traverse_channel_design.csv")
    cf = pd.read_csv(P8 / "cast4_traverse_fusion.csv")
    tb = pd.read_csv(P8 / "traverse_baseline.csv")
    # CaST-3 per protocol, like CaST-4: under `full` the two regimes disagree
    # (E rises, H falls), and this table's whole point is a per-protocol contrast.
    pb = pd.read_csv(P8 / "perprotocol_baselines.csv")
    out = []
    L = [r"% GENERATED by exp_basic/t91_main_floats.py -- do not hand-edit.",
         r"\begin{table}[t]", r"\centering",
         r"\caption{\textbf{Two tasks, not one.} Parent Hits@10, five seeds. When the "
         r"queried concept and its \textsc{is-a} edges are already in the "
         r"graph, normalizing the concept and reading its adjacency list answers the "
         r"question almost perfectly. Under \texttt{full}, direct query-to-parent retrieval "
         r"is the wrong formulation; concept normalization followed by adjacency traversal "
         r"is the appropriate decomposition. The two "
         r"exposure-controlled protocols withhold different things: \texttt{edge\_holdout} keeps the "
         r"concept indexable and removes only its answering edge, while \texttt{inductive} "
         r"removes the concept itself, so traversal degenerates into nearest-neighbor parent "
         r"transfer. \texttt{inductive} is the primary unseen-concept protocol; "
         r"\texttt{edge\_holdout} is reported as a corroborating known-concept missing-edge "
         r"setting, while \texttt{full} is retained as a diagnostic.}",
         r"\label{tab:tasks}", r"\begin{tabular}{lrrr}", r"\toprule",
         r"Setting and system & HPO & DO & GO \\", r"\midrule"]
    # T17.5: only `inductive` withholds the concept. Calling `edge_holdout` the
    # same task overstates it -- there the concept is present and indexable and
    # only its answering edge is gone.
    blocks = [
        (r"\texttt{full}", "known-concept, known-edge navigation", "full"),
        (r"\texttt{edge\_holdout}", "known-concept missing-edge completion", "edge_holdout"),
        (r"\texttt{inductive}", "unseen-concept placement", "inductive"),
    ]
    for tag, task, proto in blocks:
        d4 = lev(tc, layer="ALL", protocol=proto)
        dc = lev(cf[cf["mode"] == "frozen"], layer="ALL", protocol=proto)
        d3 = lev(pb, layer="ALL", protocol=proto)
        db = lev(tb, layer="ALL", protocol=proto)
        L.append(r"\multicolumn{4}{l}{\emph{" + tag + ": " + task + r"}} \\")
        block = [("dense", "Dense text index", dc, "value"),
                 ("cast3", r"\castthree{}", d3, "value"),
                 (FINAL_SYS, r"\textbf{\cast{}}", d4, "value"),
                 ("traverse_lex_cascade", r"Concept normalization + adjacency cascade", db, "value")]
        grid = {sy: [val(src, sy, x, col) for x in DS] for sy, _, src, col in block}
        # bold the best system per ontology, which is the comparison the table makes
        best = [np.nanmax([grid[sy][i] for sy in grid]) for i in range(len(DS))]
        for sy, nice, src, col in block:
            vals = grid[sy]
            cells = [(f"\\textbf{{{v:.3f}}}" if v == best[i] else f3(v))
                     for i, v in enumerate(vals)]
            L.append(f"\\quad {nice} & " + " & ".join(cells) + r" \\")
            out.append({"protocol": proto, "system": sy,
                        **{DSN[x]: round(v, 4) for x, v in zip(DS, vals)}})
        L.append(r"\midrule" if proto != "inductive" else "")
    L = [x for x in L if x != ""]
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    # the two-stage decomposition goes in the caption footnote
    tc2 = pd.read_csv(P8 / "traverse_cells_all.csv")
    hit = tc2[tc2.protocol == "full"]["hit_given_correct_id_lex_"].mean()
    L.insert(-1, r"\\[2pt]\footnotesize Under \texttt{full}, traversal is exact once the "
                 r"concept is identified: the parent set of a correctly identified concept "
                 rf"contains a gold answer in {hit:.4f} of cases.")
    w(TAB / "tab2_tasks.tex", L)
    dump("table2_tasks", pd.DataFrame(out))


def table3():
    cf = pd.read_csv(P8 / "cast4_traverse_fusion.csv")
    tc = pd.read_csv(P8 / "traverse_channel_design.csv")
    # T10.2: CaST-4 is frozen per protocol, so the contrast against CaST-3 has to
    # be too. t102 re-ran CaST-2/CaST-3/BM25+dense through the identical selection;
    # CaST-2's and CaST-3's vectors come out identical to the global ones, so the
    # rows below are already on one convention and only the contrast moves.
    pc = pd.read_csv(P17 / "stats_final_system.csv")
    ib = pd.read_csv(P8 / "inductive_baselines.csv")
    pop = pd.read_csv(P8 / "popularity_baseline.csv")
    rows, out = [], []
    ORDER = [("popularity", "Popularity (query-independent)", "ib"),
             ("bm25", "BM25", "cf"), ("dense", "Dense text index", "cf"),
             ("structure", r"Structure branch only ($w_H{=}1$)", "cf"),
             ("bm25_dense", "BM25 + dense", "cf"),
             ("knn_parent_vote", r"$k$-NN parent vote", "ib"),
             ("traverse", "Traversal-only feature channel", "cf"),
             ("cast2", r"\casttwo{}", "cf"), ("cast3", r"\castthree{}", "cf"),
             (FINAL_SYS, r"\textbf{\cast{}}", "tc")]

    def cell(sy, src, proto, layer, ds):
        if src == "ib":
            return val(lev(ib, layer=layer, protocol=proto), sy, ds)
        if src == "tc":
            return val(lev(tc, layer=layer, protocol=proto), sy, ds)
        return val(lev(cf[cf["mode"] == "frozen"], layer=layer, protocol=proto), sy, ds)

    # how much the two selection regimes actually differ for the weighted
    # comparators, measured rather than asserted
    pb = pd.read_csv(P8 / "perprotocol_baselines.csv")
    pb = pb[(pb.section == "level") & (pb.layer == "ALL")]
    gap = 0.0
    for proto in ("edge_holdout", "inductive"):
        for sy in ("cast2", "cast3", "bm25_dense"):
            for ds in DS:
                a = val(lev(cf[cf["mode"] == "frozen"], layer="ALL", protocol=proto), sy, ds)
                r = pb[(pb.protocol == proto) & (pb.system == sy) & (pb.dataset == ds)]
                if len(r):
                    gap = max(gap, abs(a - float(r.value.iloc[0])))
    # T17.6 withdraws "leads on all". The claim is kept only for the ladder this
    # table prints, checked cell by cell rather than asserted, and the caption
    # says so explicitly -- against the fusion rules in the supplement no rule
    # dominates, and that is a different sentence.
    _grid = [(proto, d) for proto in ("edge_holdout", "inductive") for d in DS]
    _fin = {k: cell(FINAL_SYS, "value", k[0], "ALL", k[1]) for k in _grid}
    _beaten = [k for k in _grid
               if any(cell(sy, src, k[0], "ALL", k[1]) >= _fin[k]
                      for sy, _n, src in ORDER if sy != FINAL_SYS)]
    lead = (r"\cast{} leads every row of this ladder on all three ontologies under both "
            r"protocols; against the fusion rules in the supplement no rule dominates"
            if not _beaten else
            r"\cast{} leads this ladder everywhere except " + ", ".join(
                r"\texttt{" + pr.replace("_", r"\_") + "}/" + DSN[d]
                for pr, d in _beaten))

    _g = pc[(pc.protocol == "inductive") & (pc.contrast == f"{FINAL_SYS} - cast3")]
    hpo_gap = float(_g[_g.ontology == "HPO"]["diff"].iloc[0])
    do_gap = float(_g[_g.ontology == "DO"]["diff"].iloc[0])
    L = [r"% GENERATED by exp_basic/t91_main_floats.py -- do not hand-edit.",
         r"\begin{table*}[t]", r"\centering",
         r"\caption{\textbf{Main result.} Parent Hits@10 under the two exposure-controlled "
         r"protocols, full ontology scale, $d{=}256$, five seeds, answerable queries. "
         r"Weights are published constants, one vector per protocol, selected on validation "
         r"only; \casttwo{} and \castthree{} select the same vector under both protocols "
         r"whether the search is run per protocol or across all of them. "
         # T24.8: the caption used to say BM25+dense was "quoted at the more
         # favourable of the two searches", which describes selecting on the test
         # measurement. The table never did that -- every comparator is read from
         # the across-all-protocols search, fixed in advance -- so the caption now
         # names that regime and reports how far the alternative search moves.
         rf"Every weighted comparator is quoted under the single across-protocol "
         rf"search, specified in advance; running the search per protocol instead "
         rf"moves no comparator row by more than ${gap:.3f}$. Stratum columns are for "
         # T51.3 / T93.1: the stratum columns take the unweighted mean of the
         # three ontologies' stratum scores (np.nanmean, below), while the
         # supplement reports them per ontology. A reader comparing the two
         # tables has to be told which is which, and the caption did not say.
         #
         # This comment used to say the columns "pool the answerable queries",
         # which is query-weighted pooling and is not what the line below does.
         # The caption repeated it, so the caption contradicted its own column
         # header ("mean over ontologies"). Phase 74's withdrawn disclaimer came
         # from the same place: a comment that describes an intention nobody
         # checked against the code, and that the next reader copies forward.
         r"\texttt{inductive} and average the three ontologies' stratum scores with "
         r"equal weight; Table~\ref{tab:sm-strata} reports them per "
         rf"ontology. {lead}; the margin over "
         rf"\castthree{{}} is much smaller on HPO (${hpo_gap:+.3f}$ against ${do_gap:+.3f}$ on "
         r"DO), which we state as a deployment condition rather than round away.}",
         r"\label{tab:main}",
         r"\begin{tabular}{l rrr rrr rrr}", r"\toprule",
         r"& \multicolumn{3}{c}{\texttt{edge\_holdout}} & \multicolumn{3}{c}{\texttt{inductive}}"
         r" & \multicolumn{3}{c}{\texttt{inductive}, by stratum (mean over ontologies)} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
         r"System & HPO & DO & GO & HPO & DO & GO & L-sub & L-part & L-zero \\", r"\midrule"]
    for sy, nice, src in ORDER:
        eh = [cell(sy, src, "edge_holdout", "ALL", d) for d in DS]
        ind = [cell(sy, src, "inductive", "ALL", d) for d in DS]
        strat = [np.nanmean([cell(sy, src, "inductive", L_, d) for d in DS])
                 for L_ in ("L-sub", "L-part", "L-zero")]
        L.append(f"{nice} & " + " & ".join(f3(v) for v in eh + ind + strat) + r" \\")
        out.append({"system": sy,
                    **{f"edge_holdout_{DSN[d]}": round(v, 4) for d, v in zip(DS, eh)},
                    **{f"inductive_{DSN[d]}": round(v, 4) for d, v in zip(DS, ind)},
                    **{f"inductive_{k}": (round(v, 4) if not np.isnan(v) else None)
                       for k, v in zip(("L-sub", "L-part", "L-zero"), strat)}})
    def gaps(proto):
        con = pc[(pc.protocol == proto) & (pc.contrast == f"{FINAL_SYS} - cast3")]
        return con, " / ".join(
            f"${con[con.ontology==DSN[x]]['diff'].iloc[0]:+.3f}$ "
            f"({int(con[con.ontology==DSN[x]].seeds_positive.iloc[0])}/"
            f"{int(con[con.ontology==DSN[x]].mcnemar_holm.iloc[0])})" for x in DS)
    ci, di = gaps("inductive")
    ce, de = gaps("edge_holdout")
    # the caption used to assert the final system leads everywhere; check it against
    # the table just built rather than assert it (T17.6 withdraws the blanket claim)
    KEYS = [f"edge_holdout_{d}" for d in ("HPO", "DO", "GO")] + \
           [f"inductive_{d}" for d in ("HPO", "DO", "GO")]
    fin = [o for o in out if o.get("system") == FINAL_SYS][0]
    others = [o for o in out if o.get("system") not in (FINAL_SYS, None)
              and all(k in o for k in KEYS)]
    beaten = [k for k in KEYS if any(o[k] is not None and o[k] >= fin[k] for o in others)]
    lead = (r"\cast{} leads on every ontology under both protocols"
            if not beaten else
            r"\cast{} does not lead on " + ", ".join(
                k.replace("_", r"\_") for k in beaten))
    L += [r"\bottomrule", r"\end{tabular}",
          r"\\[2pt]\footnotesize \cast{} $-$ \castthree{}, both under per-protocol "
          r"constants, paired per seed (seeds positive / seeds surviving Holm, of five). "
          rf"\texttt{{inductive}}: {di}. \texttt{{edge\_holdout}}: {de}.",
          r"\end{table*}"]
    for proto, c in (("inductive", ci), ("edge_holdout", ce)):
        for x in DS:
            r = c[c.ontology == DSN[x]].iloc[0]
            out.append({"system": f"cast_final_minus_cast3_{proto}_{DSN[x]}",
                        "value": round(float(r["diff"]), 4),
                        "n_positive": int(r.seeds_positive),
                        "holm_reject": int(r.mcnemar_holm)})
    w(TAB / "tab3_main.tex", L)
    dump("table3_main", pd.DataFrame(out))


def table4():
    c = pd.read_csv(P8 / "weight_freezing_loo.csv")
    ws = pd.read_csv(P8 / "weight_selection.csv")
    fb = pd.read_csv(P8 / "fusion_baselines.csv")
    rrf = fb[(fb.section == "contrast") & (fb.layer == "ALL") & (fb.protocol == "inductive")
             & (fb.system == "rrf_equal-cast4_zscore")]
    out = []
    L = [r"% GENERATED by exp_basic/t91_main_floats.py -- do not hand-edit.",
         r"\begin{table*}[t]", r"\centering",
         r"\caption{\textbf{The weights are published constants, and this is what publishing "
         r"them costs.} \textsc{per-cell} re-selects on every cell's own validation split, "
         r"\textsc{frozen} uses one vector for every ontology and protocol, \textsc{LOO} selects "
         r"on two ontologies and applies the result to the third untouched. Ranges are the "
         r"worst and best of the nine (protocol, ontology) cells. The second column is the "
         r"single vector that global freezing selects; what we publish for \cast{} is "
         r"the per-protocol block below it, and the cost of not doing that is the "
         r"\textsc{frozen} column. The last rows are the fallback when no validation data "
         r"exist at all.}",
         r"\label{tab:weights}", r"\begin{tabular}{lccc}", r"\toprule",
         r"System & one global vector & frozen $-$ per-cell & LOO $-$ per-cell \\", r"\midrule"]
    for sy, nice in (("cast2", r"\casttwo{}"), ("cast3", r"\castthree{}"),
                     ("cast4", r"\castfour{} (superseded)")):
        g = c[c.system == sy]
        r = ws[ws.system == sy].iloc[0]
        wt = ", ".join(f"{ch}$=${r[f'frozen_{ch}']:.2f}" for ch in "EBHT" if r[f"frozen_{ch}"] > 0)
        L.append(f"{nice} & {wt} & "
                 f"$[{g.frozen_minus_percell.min():+.3f}, {g.frozen_minus_percell.max():+.3f}]$ & "
                 f"$[{g.loo_minus_percell.min():+.3f}, {g.loo_minus_percell.max():+.3f}]$ " + r"\\")
        out.append({"system": sy, "weights": wt,
                    "frozen_minus_percell_min": round(float(g.frozen_minus_percell.min()), 4),
                    "frozen_minus_percell_max": round(float(g.frozen_minus_percell.max()), 4),
                    "loo_minus_percell_min": round(float(g.loo_minus_percell.min()), 4),
                    "loo_minus_percell_max": round(float(g.loo_minus_percell.max()), 4)})
    L.append(r"\midrule")
    L.append(r"\multicolumn{4}{l}{\emph{\cast{} publishes one vector per protocol, over five features:}} \\")
    pw = None
    for proto, nice in (("full", r"\texttt{full}"),
                        ("edge_holdout", r"\texttt{edge\_holdout}"),
                        ("inductive", r"\texttt{inductive}")):
        r = FINAL["weights"][proto]
        wt = ", ".join(f"$\\mathrm{{{k.replace('_', '')}}}{{=}}{v:.2f}$"
                       for k, v in r.items())
        L.append(f"\\quad {nice} & \\multicolumn{{3}}{{l}}{{{wt}}} " + r"\\")
        out.append({"system": f"cast_final_{proto}",
                    "weights": " ".join(f"{k}={v:.2f}" for k, v in r.items())})
    L.append(r"\midrule")
    # RRF against both CaST-4 variants: the paired contrast the fusion study ran
    # (against the single global vector) and, because the paper ships per-protocol
    # constants, the level difference against those.
    fbl = fb[(fb.section == "level") & (fb.layer == "ALL") & (fb.protocol == "inductive")
             & (fb.system == "rrf_equal")]
    pp = pd.read_csv(P8 / "traverse_channel_design.csv")
    pp = pp[(pp.section == "level") & (pp.layer == "ALL") & (pp.protocol == "inductive")
            & (pp.system == FINAL_SYS)]
    cells = " / ".join(f"${rrf[rrf.dataset==x].value.iloc[0]:+.3f}$" for x in DS)
    # T27.2: this row used to be built from the Phase 8 fusion study minus
    # traverse_channel_design -- a comparison against a superseded system, under
    # the superseded selection regime. It disagreed with Table S17 in value AND
    # in sign, which is the contradiction the third-round review flagged. Read it
    # from the frozen-system comparison instead, and state the direction of the
    # quantity in the row label so no reader has to infer it.
    ff = pd.read_csv(P17 / "fusion_final.csv")
    ff = ff[(ff.protocol == "inductive") & ff.contrast.str.contains("rrf")]
    ONT = {"hpo": "HPO", "do": "DO", "go": "GO"}
    dpp = [float(ff[ff.ontology == ONT[x]]["diff"].iloc[0]) for x in DS]
    L += [r"RRF ($k{=}60$, no scale parameter) $-$ \castfour{}, one global vector "
          r"& \multicolumn{3}{l}{" + cells + r" \; (HPO / DO / GO); superseded} \\",
          r"\quad \textbf{\cast{} $-$ RRF}, published per-protocol constants, "
          r"\texttt{inductive} & \multicolumn{3}{l}{"
          + " / ".join(f"${v:+.3f}$" for v in dpp) + r"} \\",
          r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    out.append({"system": "rrf_minus_cast4_global",
                **{DSN[x]: round(float(rrf[rrf.dataset == x].value.iloc[0]), 4) for x in DS}})
    out.append({"system": "rrf_minus_cast4_perprotocol",
                **{DSN[x]: round(v, 4) for x, v in zip(DS, dpp)}})
    w(TAB / "tab4_weights.tex", L)
    dump("table4_weights", pd.DataFrame(out))


def table5():
    cov = pd.read_csv(P8 / "realmention_coverage.csv")
    rq = pd.read_csv(P8 / "realmention_queryset.csv")
    g = pd.read_csv(P8 / "realmention_gate.csv")
    lv = rq[(rq.section == "level") & (rq.arm == "navigation")]
    out = []
    L = [r"% GENERATED by exp_basic/t91_main_floats.py -- do not hand-edit.",
         r"\begin{table}[t]", r"\centering",
         r"\caption{\textbf{Real mentions written by biomedical authors.} Queries are the "
         r"annotated mention strings of NCBI Disease and MedMentions taken verbatim, with no "
         r"template; gold answers are the \textsc{is-a} parents of the annotated concept. "
         r"Concepts are reached through the ontologies' own \texttt{xref} lines; no additional "
         r"UMLS database or API access was used for this mapping. Bracketed values are the same "
         r"systems and weights on template "
         r"queries for the same concepts. The last row is the shipped query-family gate.}",
         r"\label{tab:realmention}", r"\footnotesize",
         r"\begin{tabular}{lcc}", r"\toprule",
         r"& HPO & DO \\", r"\midrule"]
    nq = {d: int(cov[cov.ontology == d].usable_unique_queries.sum()) for d in ("hpo", "do")}
    na = {d: int(cov[cov.ontology == d].annotations.sum()) for d in ("hpo", "do")}
    L.append("Annotations screened & " + " & ".join(f"{na[d]:,}" for d in ("hpo", "do")) + r" \\")
    L.append(r"Usable (mention, concept) pairs & " +
             " & ".join(f"\\textbf{{{nq[d]:,}}}" for d in ("hpo", "do")) + r" \\")
    L.append(r"\midrule")
    for sy, nice in (("dense", "Dense text index"), ("bm25", "BM25"),
                     ("cast3", r"\castthree{}"), (FINAL_SYS, r"\textbf{\cast{}}")):
        cells = []
        for ds in ("hpo", "do"):
            r = lv[(lv.system == sy) & (lv.ontology == ds) & (lv.query_set == "real_mention")]
            t = lv[(lv.system == sy) & (lv.ontology == ds) & (lv.query_set == "template")]
            cells.append(f"{r.value.iloc[0]:.3f} ({t.value.iloc[0]:.3f})")
            out.append({"system": sy, "ontology": DSN[ds],
                        "real_mention": round(float(r.value.iloc[0]), 4),
                        "template": round(float(t.value.iloc[0]), 4)})
        L.append(f"{nice} & " + " & ".join(cells) + r" \\")
    L.append(r"\midrule")
    cells = []
    for ds in ("hpo", "do"):
        rm = float(g[(g.ontology == ds) & (g.query_set == "real_mention")]["frac_routed_QH_at_0.5"].iloc[0])
        tm = float(g[(g.ontology == ds) & (g.query_set == "template")]["frac_routed_QH_at_0.5"].iloc[0])
        cells.append(f"\\textbf{{{100*rm:.2f}\\%}} ({100*tm:.0f}\\%)")
        out.append({"system": "gate_routed_QH", "ontology": DSN[ds],
                    "real_mention": round(rm, 4), "template": round(tm, 4)})
    L += [r"Gate routes as taxonomy-navigation & " + " & ".join(cells) + r" \\",
          r"\bottomrule", r"\end{tabular}",
          r"\\[2pt]\footnotesize No corpus annotates to GO, so no real-mention set exists for it.",
          r"\end{table}"]
    w(TAB / "tab5_realmention.tex", L)
    dump("table5_realmention", pd.DataFrame(out))


def figure_inputs():
    """CSV inputs for Fig. 2; Fig. 1 is a diagram with no data."""
    a = pd.read_csv(ROOT / "reports" / "phase2_6" / "alpha_sensitivity.csv")
    a = a[(a.protocol == "inductive") & (a.query_set == "inductive_eval")]
    dump("fig2_left_alpha_sensitivity",
         a[["dataset", "alpha", "test_hits10", "lo", "hi", "n"]])
    lz = pd.read_csv(P8 / "lzero_final.csv")
    lz = lz[(lz.section == "level") & (lz.protocol == "inductive")]
    dump("fig2_right_strata", lz[["stratum", "dataset", "system", "value", "lo", "hi", "n"]])
    print("[write] figure input CSVs")


if __name__ == "__main__":
    TAB.mkdir(parents=True, exist_ok=True)
    table1(); table2(); table3(); table4(); table5(); figure_inputs()
