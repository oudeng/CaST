#!/usr/bin/env python
"""The six main-text tables and the data behind the two figures.

Everything is read from the result CSVs named below; no number is typed here.
Each table also emits its source rows to
rewrite_package/data/main_tables/*.csv so the rewrite can quote a value and the
next reviewer can check it in one step.

  Table I    ontologies, four strata, and the query-independent floor
  Table II   the two tasks, and the traversal ceiling under `full`
  Table III  main result: every baseline and CaST-2/3/4, both exposure-controlled
             protocols, with stratum columns
  Table IV   weights: per-protocol constants, freezing cost, LOO transfer, RRF
  Table V    real mentions: coverage funnel, template effect, and the gate
  Table VI   the two queries side by side; also writes its cell list

Figures are drawn by t92_main_figs.py; this script writes their input CSVs.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t251_common import REPO
from t255_seeds5_routing import run_of
# Table VI repeats two things the supplement's generator already
# computes (the fusion counts, the seed-mean transfer cost) and writes a cell
# list in the same form as the two new supplementary tables. One definition each.
from t93_sm_tables import Cells, WORD, fusion_counts, loo5_means, opnd

import json as _json
# T76.6 -- these were server absolute paths. The repository is published,
# so it must not ship a server path, username or credential.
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
# Quantities more than one table prints. Table VI repeats cells of
# Tables III and IV; each is computed here once and both tables call it.
STRATA = ("L-sub", "L-part", "L-zero")
# the main-result ladder: (system, row label, which file it is read from)
LADDER = [("popularity", "Popularity (query-independent)", "ib"),
          ("bm25", "BM25", "cf"), ("dense", "Dense text index", "cf"),
          ("structure", r"Structure branch only ($w_H{=}1$)", "cf"),
          ("bm25_dense", "BM25 + dense", "cf"),
          ("knn_parent_vote", r"$k$-NN parent vote", "ib"),
          ("traverse", "Traversal-only feature channel", "cf"),
          ("cast2", r"\casttwo{}", "cf"), ("cast3", r"\castthree{}", "cf"),
          (FINAL_SYS, r"\textbf{\cast{}}", "tc")]
LADDER_FILES = {"ib": P8 / "inductive_baselines.csv",
                "tc": P8 / "traverse_channel_design.csv",
                "cf": P8 / "cast4_traverse_fusion.csv"}
TASK_FILES = {"tc": P8 / "traverse_channel_design.csv",
              "cf": P8 / "cast4_traverse_fusion.csv",
              "tb": P8 / "traverse_baseline.csv",
              "pb": P8 / "perprotocol_baselines.csv"}
# Table tab:tasks' block: (system, row label, which file it is read from)
TASK_BLOCK = [("dense", "Dense text index", "cf"),
              ("cast3", r"\castthree{}", "pb"),
              (FINAL_SYS, r"\textbf{\cast{}}", "tc"),
              ("traverse_lex_cascade", r"Concept normalization + adjacency cascade", "tb")]


def ladder_cell(S, sy, src, proto, layer, ds):
    """One level of the main-result ladder; `src` names the file the system lives in."""
    if src == "ib":
        return val(lev(S["ib"], layer=layer, protocol=proto), sy, ds)
    if src == "tc":
        return val(lev(S["tc"], layer=layer, protocol=proto), sy, ds)
    return val(lev(S["cf"][S["cf"]["mode"] == "frozen"], layer=layer, protocol=proto), sy, ds)


def stratum_means(S, sy, src, proto="inductive"):
    """Equal-weight mean of the three ontologies' stratum scores, one per stratum."""
    return [np.nanmean([ladder_cell(S, sy, src, proto, L_, d) for d in DS])
            for L_ in STRATA]


def tasks_grid(T, proto):
    """Table tab:tasks' block for one protocol, and its levels by system."""
    def rows(key):
        d = T[key][T[key]["mode"] == "frozen"] if key == "cf" else T[key]
        return lev(d, layer="ALL", protocol=proto)
    block = [(sy, nice, rows(key), "value") for sy, nice, key in TASK_BLOCK]
    grid = {sy: [val(src, sy, x, col) for x in DS] for sy, _, src, col in block}
    return block, grid


def level_opnd(path, sy, proto, ds=None, layer="ALL", frozen=False, **kw):
    """The recipe that names a level read by lev() and val(): one cell, or with
    `ds=None` a system's cells on every ontology (to be aggregated)."""
    cond = (["section == 'level'"] + (["mode == 'frozen'"] if frozen else [])
            + [f"layer == '{layer}'", f"protocol == '{proto}'"]
            + ([f"dataset == '{ds}'"] if ds else []) + [f"system == '{sy}'"])
    return opnd(path, " and ".join(cond), "value", **kw)


def final_contrast(pc, proto, base):
    """Rows of the final system's paired contrast against `base` under one protocol."""
    return pc[(pc.protocol == proto) & (pc.contrast == f"{FINAL_SYS} - {base}")]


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

    # T76.7 -- this row existed in an earlier Table I and was dropped when the
    # table moved from t31_make_tables.py to this script. Text that quotes Table I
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
    # CaST-3 per protocol, like CaST-4: under `full` the two regimes disagree
    # (E rises, H falls), and this table's whole point is a per-protocol contrast.
    T = {k: pd.read_csv(v) for k, v in TASK_FILES.items()}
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
        L.append(r"\multicolumn{4}{l}{\emph{" + tag + ": " + task + r"}} \\")
        block, grid = tasks_grid(T, proto)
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
    S = {k: pd.read_csv(v) for k, v in LADDER_FILES.items()}
    cf = S["cf"]
    # T10.2: CaST-4 is frozen per protocol, so the contrast against CaST-3 has to
    # be too. t102 re-ran CaST-2/CaST-3/BM25+dense through the identical selection;
    # CaST-2's and CaST-3's vectors come out identical to the global ones, so the
    # rows below are already on one convention and only the contrast moves.
    pc = pd.read_csv(P17 / "stats_final_system.csv")
    pop = pd.read_csv(P8 / "popularity_baseline.csv")
    rows, out = [], []
    ORDER = LADDER

    def cell(sy, src, proto, layer, ds):
        return ladder_cell(S, sy, src, proto, layer, ds)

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
    #
    # The caption states the claim; the generator does not rewrite it. If the
    # ladder stops supporting it -- a value cannot be read, or some row is not
    # strictly below the final system in some column -- the table is not written.
    # The final system's values are read from the file the ladder lists it in.
    _src = {sy: src for sy, _n, src in ORDER}
    _grid = [(proto, d) for proto in ("edge_holdout", "inductive") for d in DS]
    _fin = {k: cell(FINAL_SYS, _src[FINAL_SYS], k[0], "ALL", k[1]) for k in _grid}
    for (proto, d), v in _fin.items():
        if not np.isfinite(v):
            raise SystemExit(f"tab:main: the final system's {proto}/{DSN[d]} value cannot be "
                             f"read from {LADDER_FILES[_src[FINAL_SYS]].name}; the table is not written")
        for sy, _n, src in ORDER:
            if sy == FINAL_SYS:
                continue
            o = cell(sy, src, proto, "ALL", d)
            if not np.isfinite(o):
                raise SystemExit(f"tab:main: {sy} {proto}/{DSN[d]} cannot be read from "
                                 f"{LADDER_FILES[src].name}; the caption's claim cannot be "
                                 f"checked, the table is not written")
            if o >= v:
                raise SystemExit(f"tab:main: {sy} is not below the final system on "
                                 f"{proto}/{DSN[d]} ({o:.4f} against {v:.4f}); the caption says "
                                 f"the final system leads every row, the table is not written")
    lead = (r"\cast{} leads every row of this ladder on all three ontologies under both "
            r"protocols; against the fusion rules in the supplement no rule dominates")

    _g = final_contrast(pc, "inductive", "cast3")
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
         # header ("mean over ontologies"). An earlier, withdrawn disclaimer came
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
        strat = stratum_means(S, sy, src)
        L.append(f"{nice} & " + " & ".join(f3(v) for v in eh + ind + strat) + r" \\")
        out.append({"system": sy,
                    **{f"edge_holdout_{DSN[d]}": round(v, 4) for d, v in zip(DS, eh)},
                    **{f"inductive_{DSN[d]}": round(v, 4) for d, v in zip(DS, ind)},
                    **{f"inductive_{k}": (round(v, 4) if not np.isnan(v) else None)
                       for k, v in zip(STRATA, strat)}})
    def gaps(proto):
        con = final_contrast(pc, proto, "cast3")
        return con, " / ".join(
            f"${con[con.ontology==DSN[x]]['diff'].iloc[0]:+.3f}$ "
            f"({int(con[con.ontology==DSN[x]].seeds_positive.iloc[0])}/"
            f"{int(con[con.ontology==DSN[x]].mcnemar_holm.iloc[0])})" for x in DS)
    ci, di = gaps("inductive")
    ce, de = gaps("edge_holdout")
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
    # T27.2: this row used to be built from an earlier fusion comparison minus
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


def table6():
    """T124 (M2-3) -- the two queries side by side: Table VI, label tab:summary.

    The row list and the source of every cell were fixed before the table was
    written. No value is typed: each is read
    from its source and formatted, and every phrase that states a fact about the
    numbers -- "five of five seeds", "least on", "largest other", "first on all
    three", "behind everywhere" -- is derived from them or refuses to be written.
    Cells this table shares with Tables III and IV and with the supplement's
    fusion and transfer tables come from the same functions those tables call.

    Beside the .tex it writes the cell list that a separate checker re-derives
    and the first author signs row by row.
    """
    T = {k: pd.read_csv(v) for k, v in TASK_FILES.items()}
    S = {k: pd.read_csv(v) for k, v in LADDER_FILES.items()}
    cfg_f = ROOT / "FINAL_CONFIG.json"
    pc_f = P17 / "stats_final_system.csv"
    ff_f = P17 / "fusion_final.csv"
    tv_f = P17 / "temporal_vs_inductive.csv"
    tca_f = P8 / "traverse_cells_all.csv"
    lofo_f = ROOT / "reports" / "phase123" / "a3_leave_one_out" / "a3_leave_one_feature_out.csv"
    loo_f = ROOT / "reports" / "phase12" / "loo_5channel.csv"
    pc, ff, tv, tca, lofo, loo = (pd.read_csv(x) for x in (pc_f, ff_f, tv_f, tca_f, lofo_f, loo_f))

    HDR = ["", r"Known-ontology navigation (\texttt{full})",
           r"Unseen-concept placement (\texttt{inductive})", "Established in"]
    NAV, PLA, EST = HDR[1:]
    BOTH = f"{NAV} + {PLA}"
    WIDE = r"\multicolumn{2}{>{\raggedright\arraybackslash}p{0.693\textwidth}}{"
    ONT = [DSN[d] for d in DS]
    N = len(DS)
    C = Cells("tab:summary", TAB / "tab6_summary.tex")
    R = []

    def stop(why):
        raise SystemExit(f"tab:summary: {why}; the table is not written")

    def tri(row, col, vals, fmt, ops, **kw):
        """Three numbers in HPO/DO/GO order; a signed one is set in math mode."""
        out = []
        for i, v in enumerate(vals):
            k = {a: (b[i] if isinstance(b, list) else b) for a, b in kw.items()}
            s = C.val(row, col, v, fmt, ops[i], **k)
            out.append(f"${s}$" if "+" in fmt else s)
        return "/".join(out)

    def line(row, nav=None, pla=None, both=None, est=""):
        C.text(row, EST, est, kind="pointer")
        if both is None:
            R.append(f"{row} & {nav} & {pla} & {est}" + r" \\")
        else:
            R.append(f"{row} & {WIDE}{both}}} & {est}" + r" \\")

    def heading(text):
        C.text(text, "(row)", text, kind="heading")
        R.append(rf"\multicolumn{{{len(HDR)}}}{{@{{}}l}}{{{text}}} \\")

    def one(d, what):
        if len(d) != 1:
            stop(f"{what} selects {len(d)} rows")
        return d.iloc[0]

    # -- what is stored, and the method that fits: wording, no source ---------
    r = "Stored at query time"
    line(r, C.text(r, NAV, r"the queried concept and its answering \textsc{is-a} edge"),
         C.text(r, PLA, "neither: the concept is in no training edge and not in the index"),
         est=r"Sec.~\ref{sec:tasks}")
    r = "Appropriate method"
    line(r, C.text(r, NAV, "concept normalization, then an adjacency lookup"),
         C.text(r, PLA, r"\cast{}: calibrated fusion of four candidate sources"),
         est=r"Table~\ref{tab:tasks}")

    # -- levels: the block of Table tab:tasks, from the function that builds it -
    r = "Parent Hits@10"
    LOOK = "traverse_lex_cascade"
    KEY = {sy: key for sy, _, key in TASK_BLOCK}
    grid = {p: tasks_grid(T, p)[1] for p in ("full", "inductive")}

    def lv(sy, proto):
        return [[level_opnd(TASK_FILES[KEY[sy]], sy, proto, d, frozen=KEY[sy] == "cf")]
                for d in DS]
    # the row prints two systems under `full` and one under `inductive`; it would
    # mislead if a system it leaves out were the best of its block on some ontology
    for proto, shown in (("full", (LOOK, FINAL_SYS)), ("inductive", (FINAL_SYS,))):
        for i in range(N):
            top = max(grid[proto], key=lambda s: grid[proto][s][i])
            if top not in shown:
                stop(f"{top} is the highest of Table tab:tasks' {proto} block on {ONT[i]}")
    nav = ("lookup " + tri(r, NAV, grid["full"][LOOK], "{:.3f}", lv(LOOK, "full"))
           + r"; \cast{} " + tri(r, NAV, grid["full"][FINAL_SYS], "{:.3f}", lv(FINAL_SYS, "full")))
    pla = r"\cast{} " + tri(r, PLA, grid["inductive"][FINAL_SYS], "{:.3f}",
                            lv(FINAL_SYS, "inductive"))
    line(r, nav, pla, est=r"Table~\ref{tab:tasks}")

    # -- the margin each task turns on ---------------------------------------
    r = "Margin that matters"
    g = grid["full"]
    if not all(g["cast3"][i] > g["dense"][i] for i in range(N)):
        stop("CaST w/o traversal is not the stronger of the two traversal-free rows under full")
    C.rule(r, NAV, "the strongest traversal-free retriever", N,
           [o for i in range(N) for o in (lv("cast3", "full")[i][0], lv("dense", "full")[i][0])],
           "count_positive(a-b)",
           "of the two rows of Table tab:tasks' full block that read no graph at query "
           "time, CaST w/o traversal is the higher on every ontology",
           sources=[x for i in range(N) for x in (g["cast3"][i], g["dense"][i])])
    nav = (r"lookup over the strongest traversal-free retriever, \castthree{}: "
           + tri(r, NAV, [g[LOOK][i] - g["cast3"][i] for i in range(N)], "{:+.3f}",
                 [[lv(LOOK, "full")[i][0], lv("cast3", "full")[i][0]] for i in range(N)],
                 op="a-b", sources=[[g[LOOK][i], g["cast3"][i]] for i in range(N)]))
    con = final_contrast(pc, "inductive", "bm25_dense")
    base = f"protocol == 'inductive' and contrast == '{FINAL_SYS} - bm25_dense'"
    pla = (r"\cast{} over tuned BM25\,+\,dense: "
           + tri(r, PLA, [one(con[con.ontology == o], f"{base}, {o}")["diff"] for o in ONT],
                 "{:+.3f}", [[opnd(pc_f, base + f" and ontology == '{o}'", "diff")] for o in ONT]))
    line(r, nav, pla, est=r"Tables~\ref{tab:tasks}, \ref{tab:main}")
    R.append(r"\midrule")

    # -- the parameters: the published vector of each protocol ---------------
    FEAT = list(FINAL["weights"]["full"])
    if list(FINAL["weights"]["inductive"]) != FEAT:
        stop("the two weight vectors do not list the same features in the same order")
    r = "Published weights (" + ", ".join(k.replace("_", "") for k in FEAT) + ")"

    def vec(col, proto):
        return "(" + ", ".join(
            C.val(r, col, FINAL["weights"][proto][k], "{:.2f}",
                  [opnd(cfg_f, "", f"weights.{proto}.{k}", "json")]) for k in FEAT) + ")"
    line(r, vec(NAV, "full"), vec(PLA, "inductive"), est=r"Table~\ref{tab:weights}")

    # -- what each weight is worth: leave-one-feature-out ----------------------
    r = "Loss when one weight is set to zero"
    LOSS = {"B": "BM25"}      # the weight called B is BM25's; the others as in the row above

    def loss(col, proto):
        g = lofo[lofo.protocol == proto]
        sel = f"protocol == '{proto}'"
        drop = {k: [float(one(g[(g.feature_zeroed == k) & (g.ontology == o)],
                              f"{sel}, {k}, {o}")["drop"]) for o in ONT] for k in FEAT}
        # a feature is named when losing it costs the most on at least one ontology;
        # everything else is summarized by its largest single fall
        tops = [max(FEAT, key=lambda k: drop[k][i]) for i in range(N)]
        named = [k for k in FEAT if k in tops]
        rest = [k for k in FEAT if k not in named]
        if not rest:
            stop(f"every feature is the largest loss somewhere under {proto}")
        win = [opnd(lofo_f, sel + f" and ontology == '{o}'", "drop",
                    "argmax:feature_zeroed", n=len(FEAT)) for o in ONT]
        parts = []
        for k in named:
            name = LOSS.get(k, k.replace("_", ""))
            C.rule(r, col, name, ",".join(sorted(named)), win, "set",
                   "a feature is named when setting its weight to zero costs the most on "
                   "at least one ontology", sources=tops, inputs=dict(zip(ONT, tops)))
            parts.append(name + " " + tri(
                r, col, drop[k], "{:.3f}",
                [[opnd(lofo_f, sel + f" and ontology == '{o}' and feature_zeroed == '{k}'",
                       "drop")] for o in ONT]))
        top = max((drop[k][i], k, ONT[i]) for k in rest for i in range(N))
        return ", ".join(parts) + "; largest other " + C.val(
            r, col, top[0], "{:.3f}",
            [opnd(lofo_f, sel + f" and feature_zeroed not in {named!r}", "drop", "max",
                  n=len(rest) * N)],
            rule="the largest fall among the features this cell does not name, over the "
                 "three ontologies",
            inputs={"feature": top[1], "ontology": top[2], "compared": rest})
    line(r, loss(NAV, "full"), loss(PLA, "inductive"), est=r"Table~\ref{tab:sm-lofo}")
    R.append(r"\midrule")

    heading(r"\emph{Trade-offs within placement}")

    # -- the traversal channel: Table tab:main's footnote, same rows ----------
    r = "Traversal channel"
    base = f"protocol == 'inductive' and contrast == '{FINAL_SYS} - cast3'"
    con = final_contrast(pc, "inductive", "cast3")
    rows = [one(con[con.ontology == o], f"{base}, {o}") for o in ONT]
    seeds = {int(x.n_seeds) for x in rows}
    if len(con) != N or len(seeds) != 1 or any(
            int(x.seeds_positive) != int(x.n_seeds) or int(x.mcnemar_holm) != int(x.n_seeds)
            for x in rows):
        stop("the traversal contrast is not positive and Holm-significant in every seed "
             "on every ontology")
    n = seeds.pop()
    every = C.rule(
        r, BOTH, f"{WORD[n]} of {WORD[n]} seeds each", N,
        [opnd(pc_f, base + f" and seeds_positive == {n} and mcnemar_holm == {n} "
              f"and n_seeds == {n}", "", "count"), opnd(pc_f, base, "", "count")],
        "all", "on every ontology the difference is positive in every seed and every seed "
        "survives Holm under McNemar's exact test",
        sources=[N, len(con)],
        inputs={o: {"seeds_positive": int(x.seeds_positive),
                    "mcnemar_holm": int(x.mcnemar_holm), "n_seeds": int(x.n_seeds)}
                for o, x in zip(ONT, rows)})
    diffs = [float(x["diff"]) for x in rows]
    low = ONT[int(np.argmin(diffs))]
    least = C.rule(r, BOTH, f"least on {low}", low,
                   [opnd(pc_f, base, "diff", "argmin:ontology", n=N)], "a",
                   "the ontology on which the difference is smallest",
                   sources=[low], inputs=dict(zip(ONT, diffs)))
    line(r, both="adds " + tri(r, BOTH, diffs, "{:+.3f}",
                               [[opnd(pc_f, base + f" and ontology == '{o}'", "diff")]
                                for o in ONT])
         + r" over \castthree{}, " + every + "; " + least, est=r"Table~\ref{tab:main}")

    # -- by lexical stratum: Table tab:main's stratum columns, same function --
    r = "Lexical stratum"
    FILE_OF = {sy: src for sy, _, src in LADDER}

    def strat(sy):
        src = FILE_OF[sy]
        return stratum_means(S, sy, src), [
            [level_opnd(LADDER_FILES[src], sy, "inductive", layer=L_, frozen=src == "cf",
                        agg="mean", n=N)] for L_ in STRATA]
    (b, b_ops), (c, c_ops) = strat("bm25_dense"), strat(FINAL_SYS)
    gain = [float(c[i] - b[i]) for i in range(len(STRATA))]
    if STRATA[int(np.argmax(gain))] != "L-zero":
        stop("the gain over BM25 + dense is not largest on L-zero")
    claim = C.rule(
        r, BOTH, "the gain is largest where the query shares no content token with a gold "
        "parent's label",
        "L-zero", [o for i in range(len(STRATA)) for o in (c_ops[i][0], b_ops[i][0])],
        "argmax(a-b):" + ",".join(STRATA),
        "of the three strata, CaST minus BM25 + dense is largest on L-zero",
        sources=[float(x) for i in range(len(STRATA)) for x in (c[i], b[i])],
        inputs=dict(zip(STRATA, gain)))
    line(r, both="/".join(STRATA) + r", mean over ontologies: BM25\,+\,dense "
         + tri(r, BOTH, b, "{:.3f}", b_ops) + r", \cast{} " + tri(r, BOTH, c, "{:.3f}", c_ops)
         + "; " + claim, est=r"Table~\ref{tab:main}")

    # -- concepts added in later releases: ranks and margins inside the temporal
    #    column only; the delta column mixes two embeddings and is never read ---
    r = "Genuinely new concepts"
    fin = tv[tv.system == "cast_final"]
    if len(fin) != N or not (fin.rank_temporal == 1).all():
        stop("the final system is not first in the temporal column on every ontology")
    first = C.rule(
        r, BOTH, f"stays first on all {WORD[N]} ontologies", N,
        [opnd(tv_f, "system == 'cast_final' and rank_temporal == 1", "", "count"),
         opnd(tv_f, "system == 'cast_final'", "", "count")], "all",
        "the final system has rank 1 within the temporal column on every ontology",
        sources=[N, len(fin)],
        inputs={o: int(one(fin[fin.ontology == o], o).rank_temporal) for o in ONT})

    def temporal(sy):
        return [float(one(tv[(tv.system == sy) & (tv.ontology == o)], f"{sy}, {o}").temporal)
                for o in ONT]
    a, b3 = temporal("cast_final"), temporal("cast3")
    line(r, both=r"on concepts added in later releases \cast{} " + first
         + r"; margin over \castthree{} "
         + tri(r, BOTH, [x - y for x, y in zip(a, b3)], "{:+.3f}",
               [[opnd(tv_f, f"ontology == '{o}' and system == 'cast_final'", "temporal"),
                 opnd(tv_f, f"ontology == '{o}' and system == 'cast3'", "temporal")]
                for o in ONT], op="a-b", sources=[[x, y] for x, y in zip(a, b3)]),
         est=r"Table~\ref{tab:sm-temporal}")
    R.append(r"\midrule")

    heading(r"\emph{Common to both}")

    # -- constants no protocol changes ----------------------------------------
    r = "Fixed constants"
    PAT = r"top (\d+)"
    pool = C.val(r, BOTH, re.search(PAT, FINAL["pool"]).group(1), "{:d}",
                 [opnd(cfg_f, "", "pool", "json_regex:" + PAT)])
    ks = {int(x) for x in tca.stage1_k}
    if len(ks) != 1:
        stop("traverse_cells_all.csv records more than one stage-1 depth")
    k = C.val(r, BOTH, ks.pop(), "{:d}", [opnd(tca_f, "", "stage1_k", "unique")])
    dim = C.val(r, BOTH, FINAL["dim"], "{:d}", [opnd(cfg_f, "", "dim", "json")])
    line(r, both=pool + " candidates per source; traversal reads the dense top $K{=}" + k
         + "$; $d{=}" + dim + r"$; BM25's $(k_1, b)$ selected on validation",
         # the pool and K are set in Sec. V, BM25's (k1, b) in Sec. IV, d in the caption of
         # tab:main (printed as Table IV)
         est=r"Secs.~\ref{sec:protocol}, \ref{sec:method}; Table~\ref{tab:main}")

    # -- transfer: the seed means Table tab:sm-loo5 prints, same function -----
    r = "Weights not re-tuned"
    g5 = loo5_means(loo)
    g5 = g5[g5.system == FINAL_SYS]
    worst = g5.loc[g5.loo_minus_percell.idxmin()]
    cost = -float(worst.loo_minus_percell)
    if cost <= 0:
        stop("leave-one-ontology-out costs nothing anywhere")
    line(r, both="chosen on two ontologies and applied to the third, they cost at most "
         + C.val(r, BOTH, cost, "{:.3f}",
                 [opnd(loo_f, f"system == '{FINAL_SYS}'", "loo_minus_percell", "min",
                       group=["dataset", "protocol"],
                       n=int((loo.system == FINAL_SYS).sum()))],
                 op="-a", sources=[-cost],
                 rule="the largest seed-mean loss of leave-one-ontology-out against per-cell "
                      "selection over the (protocol, ontology) cells of the five-feature "
                      "system, printed to the three decimals the paper already prints",
                 inputs={"protocol": str(worst.protocol), "dataset": str(worst.dataset),
                         "cells": int(len(g5))})
         + " in any of the nine protocol--ontology cells",
         est=r"Table~\ref{tab:sm-loo5}")

    # -- the fusion rule: the counts of Table tab:sm-fusion's caption, same code
    r = "Another fusion rule"
    RANKED = ["cast_final - rank", "cast_final - rrf_equal"]
    alt = ff[ff.contrast.isin(RANKED)]
    if len(alt) != len(RANKED) * ff.protocol.nunique() * N or not (alt["diff"] > 0).all():
        stop("RRF or rank fusion is not behind in every protocol and ontology")
    among = f"contrast in {RANKED!r}"
    behind = C.rule(
        r, BOTH, "RRF and rank fusion are behind everywhere", len(alt),
        [opnd(ff_f, among + " and diff > 0", "", "count"), opnd(ff_f, among, "", "count")],
        "all", "CaST minus rank fusion and CaST minus RRF are positive in every protocol "
        "and on every ontology", sources=[int((alt["diff"] > 0).sum()), len(alt)])
    # The counts this row gives belong to the two score-normalizing rules (min--max
    # and the logistic combiner), the alternatives that are not rank-based, so they
    # are counted on those rules' contrasts only. Table tab:sm-fusion's caption
    # counts over all four alternatives and keeps doing so (t93.sm_fusion_baselines).
    NORM = sorted(set(ff.contrast) - set(RANKED))
    norm = ff[ff.contrast.isin(NORM)]
    if len(NORM) != 2 or len(norm) != len(NORM) * ff.protocol.nunique() * N:
        stop(f"the score-normalizing rules are {NORM!r} with {len(norm)} contrasts, not two "
             f"rules over every protocol and ontology")
    if (ff["diff"] < 0).sum() != (norm["diff"] < 0).sum():
        stop("CaST is nominally behind a rank-based rule somewhere; 'nominally ahead' would "
             "not belong to min--max and the logistic combiner alone")
    within = f"contrast in {NORM!r}"
    cnt = fusion_counts(norm)
    line(r, both=behind + "; min--max and a logistic combiner are indistinguishable from "
         "the published constants in "
         + C.val(r, BOTH, cnt["tie"], "{:d}",
                 [opnd(ff_f, within + " and mcnemar_holm == 0", "", "count")],
                 rule="contrasts of these two rules in which no seed survives Holm under "
                      "McNemar's exact test")
         + " of their "
         + C.val(r, BOTH, cnt["n"], "{:d}", [opnd(ff_f, within, "", "count")],
                 rule="contrasts of these two rules in the fusion study")
         + " contrasts across the three protocols and nominally ahead in "
         + C.val(r, BOTH, cnt["behind"], "{:d}",
                 [opnd(ff_f, within + " and diff < 0", "", "count")],
                 rule="contrasts of these two rules in which CaST minus the alternative is "
                      "negative"),
         est=r"Table~\ref{tab:sm-fusion}")

    L = [r"% GENERATED by exp_basic/t91_main_floats.py -- do not hand-edit.",
         r"\begin{table*}[t]", r"\centering",
         r"\caption{\revisedcap[M2-3]{\textbf{The two queries side by side: case, method, "
         r"parameters and trade-offs.} Parent Hits@10, five seeds; triples are "
         + "/".join(ONT) + r". The columns are different tasks (Table~\ref{tab:tasks}): "
         r"values compare down a column, not across. The last column says where a row is "
         r"established (S: supplement).}}",
         r"\label{tab:summary}",
         r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.165\textwidth}"
         r">{\raggedright\arraybackslash}p{0.335\textwidth}"
         r">{\raggedright\arraybackslash}p{0.335\textwidth}"
         r">{\raggedright\arraybackslash}p{0.095\textwidth}@{}}",
         r"\toprule", " & ".join(HDR) + r" \\", r"\midrule"]
    L += R + [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    w(TAB / "tab6_summary.tex", L)
    dump("table6_summary_cells", C.frame())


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
    table1(); table2(); table3(); table4(); table5(); table6(); figure_inputs()
