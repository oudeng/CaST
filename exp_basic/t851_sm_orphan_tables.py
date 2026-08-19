#!/usr/bin/env python3
"""Producer for the four SM tables that had none (decision 25, Phase 85).

Phase 80 found four tables the supplement \\input and no script wrote. Phase 82
showed 6 of the 21 cells overlapping the main text disagreed; Phase 83 measured
the strata gap (64/120 cells, all in weight-dependent rows); Phase 84's gates
showed that a single `frozen` recipe was WRONG -- it would have changed two cells
that already agreed with the main text.

THE RULE (one sentence, about protocols, not cells):

    each table is read at the regime its protocol is published under -- under `full`
    the weighted systems take the per-protocol vector, and under the two leakage-free
    protocols everything takes the single across-protocol (frozen) search.

A first attempt made the rule depend on the system rather than the protocol and got
19 of 21 overlapping cells; the two it missed were BM25+dense under `inductive`,
because Table III's caption states the opposite of what that rule assumed:

    Every weighted comparator is quoted under the single across-protocol search,
    specified in advance; running the search per protocol instead moves no
    comparator row by more than $0.005$.

The regime is a property of the protocol, not of the system.

This is not a mixed source assembled to fit; it is what t91_main_floats.py already
does across its own two tables. Its table2() carries the reason verbatim:

    # CaST-3 per protocol, like CaST-4: under `full` the two regimes disagree
    # (E rises, H falls), and this table's whole point is a per-protocol contrast.

Two facts make the rule total rather than a patchwork, both measured, not assumed:
  * under edge_holdout and inductive the two regimes give CaST-3 and CaST-2 the
    same value, which is what Table III's caption already states;
  * the single-signal systems have no weights to select, so all three regimes give
    them identical values -- 0 of 72 cells differ by more than 0.0005.

The metrics tables are refreshed from the corrected (mirrored) validation split.
t591_ladder_metrics_valfix.py computed those in Phase 59 and recorded that these
two tables "were the last artifacts in this paper still printing numbers selected
on the uncorrected split"; the corrected values were never written back.

Captions are preserved byte for byte -- only the numeric body is rewritten.

    python exp_basic/t851_sm_orphan_tables.py [--check]

--check writes nothing and reports what would change.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
P8 = ROOT / "reports" / "phase8"
P59 = ROOT / "reports" / "phase59"
ST = ROOT / "paper_JBHI_R1" / "SM" / "tables"
DS = ["hpo", "do", "go"]
DSN = {"hpo": "HPO", "do": "DO", "go": "GO"}
LAYERS = ["ALL", "L-sub", "L-part", "L-zero"]
STRATA_COLS = [("dense", "Dense"), ("bm25", "BM25"), ("bm25_dense", "BM25+dense"),
               ("cast2", "CaST w/o BM25 or traversal"), ("cast3", "CaST w/o traversal")]
WEIGHTED = {"bm25_dense", "cast2", "cast3"}          # have a vector to select
LADDER = [("Dense text", "euclid_text"), ("Structure only", "quam_no_gate"),
          ("Gate (R0)", "gate"), ("Gate, recalibrated", "gate_recalibrated"),
          ("CaST w/o BM25 or traversal", "alpha_const"), ("+ routing", "feasible_two_level"),
          ("+ oracle", "oracle_two_level")]
METRICS = ["hits5_new", "mrr_new", "anc_f1_new"]


def strata_value(cf, pb, system, proto, layer, ds):
    """The rule, in one place: per-protocol only under `full`, frozen elsewhere."""
    if system in WEIGHTED and proto == "full":
        r = pb[(pb.protocol == proto) & (pb.layer == layer)
               & (pb.system == system) & (pb.dataset == ds)]
    else:
        r = cf[(cf.protocol == proto) & (cf.layer == layer)
               & (cf.system == system) & (cf.dataset == ds)]
    return float(r.value.iloc[0]) if len(r) else None


def rewrite_strata(path, proto, cf, pb):
    src = path.read_text(encoding="utf-8")
    out, ds, changed = [], None, 0
    for line in src.splitlines():
        s = line.strip()
        if s.endswith(r"\\") and not s.startswith("%"):
            cells = [c.strip() for c in s[:-2].split("&")]
            m = re.search(r"(HPO|DO|GO)", cells[0])
            if m:
                ds = m.group(1)
            layer = re.sub(r"[^A-Za-z-]", "", cells[1]) if len(cells) > 1 else ""
            if layer in LAYERS and ds and len(cells) >= 7:
                dsk = [k for k, v in DSN.items() if v == ds][0]
                for i, (key, _n) in enumerate(STRATA_COLS):
                    v = strata_value(cf, pb, key, proto, layer, dsk)
                    if v is None:
                        continue
                    new = f"{v:.3f}"
                    old = re.search(r"(\d+\.\d+)", cells[2 + i])
                    if old and abs(float(old.group(1)) - v) >= 0.0005:
                        changed += 1
                    cells[2 + i] = new
                out.append(" & ".join(cells) + r" \\")
                continue
        out.append(line)
    return "\n".join(out) + "\n", changed


def metrics_value(dif, key, proto, ds, met):
    """The metrics rule, in one place -- the twin of strata_value() above.

    Phase 118 (ruling 45) made t31 the only writer of number_provenance.csv, and
    t31 has to register what these four tables print. It calls this function and
    strata_value() rather than restating the lookups, so the rule stays here, in
    the script that owns these tables, and the provenance cannot drift from them.
    """
    r = dif[(dif.protocol == proto) & (dif.dataset == ds) & (dif.system == key)]
    return float(r[met].iloc[0]) if len(r) else None


def provenance_rows(cf, pb, dif):
    """(table, cell, value, source, note) for every cell these four tables print."""
    out = []
    for fname, proto, kind in [("sm_tab_strata_inductive.tex", "inductive", "strata"),
                               ("sm_tab_strata_full.tex", "full", "strata"),
                               ("sm_tab_metrics_inductive.tex", "inductive", "metrics"),
                               ("sm_tab_metrics_full.tex", "full", "metrics")]:
        tab = fname.replace(".tex", "")
        if kind == "strata":
            for layer in LAYERS:
                for dsk, dsn in DSN.items():
                    for key, nice in STRATA_COLS:
                        v = strata_value(cf, pb, key, proto, layer, dsk)
                        if v is None:
                            continue
                        weighted = key in WEIGHTED and proto == "full"
                        out.append({"table": tab,
                                    "cell": f"{nice}/{layer}/{dsn}",
                                    "value": f"{v:.3f}",
                                    "source": ("phase8/perprotocol_baselines.csv" if weighted
                                               else "phase8/cast4_traverse_fusion.csv"),
                                    "note": f"protocol={proto}, layer={layer}, system={key}"
                                            + (", per-protocol weights (full only)" if weighted
                                               else ", frozen weights")})
        else:
            for label, key in LADDER:
                for ds in DS:
                    for met in METRICS:
                        v = metrics_value(dif, key, proto, ds, met)
                        if v is None:
                            continue
                        out.append({"table": tab,
                                    "cell": f"{label}/{DSN[ds]}/{met}",
                                    "value": f"{v:.3f}",
                                    "source": "phase59/metrics_valfix_diff.csv",
                                    "note": f"protocol={proto}, system={key}, metric={met}"})
    return out


def rewrite_metrics(path, proto, dif):
    src = path.read_text(encoding="utf-8")
    out, changed = [], 0
    for line in src.splitlines():
        s = line.strip()
        if s.endswith(r"\\") and not s.startswith("%"):
            cells = [c.strip() for c in s[:-2].split("&")]
            label = re.sub(r"\\quad\s*|\\[a-zA-Z]+\{?|\}", "", cells[0]).strip()
            key = dict(LADDER).get(label)
            if key and len(cells) >= 10:
                for i, ds in enumerate(DS):
                    r = dif[(dif.protocol == proto) & (dif.dataset == ds)
                            & (dif.system == key)]
                    if not len(r):
                        continue
                    for j, met in enumerate(METRICS):
                        v = metrics_value(dif, key, proto, ds, met)
                        old = re.search(r"(\d+\.\d+)", cells[1 + i * 3 + j])
                        if old and abs(float(old.group(1)) - v) >= 0.0005:
                            changed += 1
                        cells[1 + i * 3 + j] = f"{v:.3f}"
                out.append(" & ".join(cells) + r" \\")
                continue
        out.append(line)
    return "\n".join(out) + "\n", changed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="write nothing")
    args = ap.parse_args()

    cf = pd.read_csv(P8 / "cast4_traverse_fusion.csv")
    cf = cf[(cf.section == "level") & (cf["mode"] == "frozen")]
    pb = pd.read_csv(P8 / "perprotocol_baselines.csv")
    pb = pb[pb.section == "level"]
    dif = pd.read_csv(P59 / "metrics_valfix_diff.csv")

    jobs = [("sm_tab_strata_inductive.tex", "inductive", "strata"),
            ("sm_tab_strata_full.tex", "full", "strata"),
            ("sm_tab_metrics_inductive.tex", "inductive", "metrics"),
            ("sm_tab_metrics_full.tex", "full", "metrics")]
    total = 0
    for fname, proto, kind in jobs:
        p = ST / fname
        if kind == "strata":
            body, chg = rewrite_strata(p, proto, cf, pb)
        else:
            body, chg = rewrite_metrics(p, proto, dif)
        total += chg
        head = "GENERATED by exp_basic/t851_sm_orphan_tables.py -- do not hand-edit."
        body = re.sub(r"^% GENERATED[^\n]*", "% " + head, body, count=1)
        # T89.2 -- all four captions promised "mean +/- std" while every cell holds a
        # single scalar. Phase 85 rewrote these bodies cell by cell and verified each
        # value, and preserved the captions byte for byte so as not to touch wording --
        # which carried the defect through untouched. Verifying numbers and reading
        # words are different acts.
        body = body.replace(r"5 seeds (mean $\pm$ std)", "5 seeds (mean)")
        body = body.replace(r"(mean $\pm$ std over 5 seeds)", "(mean over 5 seeds)")
        if not args.check:
            p.write_text(body, encoding="utf-8")
        print(f"  {'[check] ' if args.check else '[write] '}{fname}: "
              f"{chg} cell(s) change")
    print(f"[tables] {total} cells changed in total"
          + ("  (nothing written)" if args.check else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
