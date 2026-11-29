#!/usr/bin/env python
"""Regenerate main-text Tables I-VI and Fig. 2 from files inside this checkout.

    python exp_basic/regen_main_floats.py            # writes regen_out/
    python exp_basic/regen_main_floats.py --out DIR  # writes DIR/
    python exp_basic/regen_main_floats.py --no-check # skip the comparison
    python exp_basic/regen_main_floats.py --allow-changed-inputs
                                                     # run on CSVs you recomputed

What it runs
------------
    t91_main_floats.py   Tables I-VI (tab1_ontologies, tab2_tasks, tab3_main,
                         tab4_weights, tab5_realmention, tab6_summary), the
                         source rows of Tables I-V, the two CSVs Fig. 2 is
                         drawn from, and the cell list of Table VI
    t92_main_figs.py     Fig. 2 (fig2_calibration_strata.pdf / .png)

Why a wrapper
-------------
The two generators find their inputs relative to the layout of the repository
they were developed in:

    <root>/FINAL_CONFIG.json
    <root>/reports/<subdirectory>/*.csv   (column `staged_as` of results/regen_inputs.tsv)
    <root>/code_HyEm/exp_basic/<generator>.py
    <root>/code_HyEm/data_R1/seeds5/<cell>/<ontology>/<n>_seed0/{stats,parents}.json

and they write next to those inputs.  This package ships the same files flat,
under results/.  Run as they are from a checkout, the generators therefore look
for their inputs -- and create their output directories -- in the PARENT of the
checkout.

This script does not edit the generators.  It rebuilds the layout above in a
scratch "view" directory, from the map in results/regen_inputs.tsv, copies the
unmodified generators into it, runs them there, and collects what they wrote.
Every path it writes is under --out.

Before anything runs, every file listed in results/regen_inputs.tsv is checked
against the size and sha256 recorded there. The map lists two kinds of file:

    inputs      the files the two generators read (a path in `staged_as`).
                A missing input stops the script before any generator runs;
                so does an input whose bytes differ from the map, unless
                --allow-changed-inputs is given.
    other       every other file shipped under results/ (`staged_as` is `-`).
                The generators do not read them, so a missing or changed one
                is reported as a warning and the run goes on.

What "identical" means
----------------------
results/regen_expected.sha256 holds the sha256 of every compared file as it was
produced for the manuscript.  The .tex tables and the .csv files are plain text
and are expected to match exactly.  The figure files embed the Matplotlib
version and its fonts; they match exactly under Matplotlib 3.10.8 and are
reported, not failed, otherwise -- the numbers they plot are the two
fig2_*.csv files, which are checked exactly.  The cell list of Table VI
(main/cell_lists/) is written for inspection and is not compared.

Exit status: 0 all exact checks passed (or --no-check); 1 a generator failed
or an exact check failed; 2 an input of the generators is missing, or does not
match the map and --allow-changed-inputs was not given. Warnings about the
other files do not change the exit status.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
INPUT_MAP = REPO / "results" / "regen_inputs.tsv"
EXPECTED = REPO / "results" / "regen_expected.sha256"

# generators, in the order they must run (t92 reads what t91 writes)
GENERATORS = ["t91_main_floats.py", "t92_main_figs.py"]
# modules the generators import from their own directory
IMPORTED = ["t93_sm_tables.py", "t251_common.py", "t251_disc.py",
            "t251_routing.py", "t255_seeds5_routing.py"]
# directories the generators write into (created up front, inside the view)
LANDING = ["paper_JBHI_R1/main/tables", "paper_JBHI_R1/main/fig",
           "rewrite_package/data/main_tables", "rewrite_package/data/sm_tables"]
# (directory the generators write, directory under --out, pattern)
COLLECT = [
    ("paper_JBHI_R1/main/tables", "main/tables", "tab[1-6]_*.tex"),
    ("paper_JBHI_R1/main/fig", "main/fig", "fig2_calibration_strata.*"),
    ("rewrite_package/data/main_tables", "main/source_rows", "table[1-5]_*.csv"),
    ("rewrite_package/data/main_tables", "main/source_rows", "fig2_*.csv"),
    ("rewrite_package/data/main_tables", "main/cell_lists", "*_cells.csv"),
]
# files whose bytes depend on the plotting library, not only on the data
VERSION_DEPENDENT = ("main/fig/",)
# files written for inspection only
NOT_COMPARED = ("main/cell_lists/",)
NOT_STAGED = "-"                    # staged_as of a file that is checked but not an input
MARK_OUT, MARK_VIEW = ".regen_out", ".regen_view"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_map() -> list[dict]:
    with open(INPUT_MAP, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader((l for l in f if not l.startswith("#")),
                                   delimiter="\t"))
    return rows


def check_files(rows) -> tuple[list[str], list[str]]:
    """(problems with inputs of the generators, problems with the other files)"""
    bad_in, bad_other = [], []
    for r in rows:
        bad = bad_other if r["staged_as"] == NOT_STAGED else bad_in
        p = REPO / r["public_path"]
        if not p.is_file():
            bad.append(f"missing   {r['public_path']}")
        elif p.stat().st_size != int(r["bytes"]) or sha256(p) != r["sha256"]:
            bad.append(f"differs   {r['public_path']}  (not the file the map "
                       f"records: {p.stat().st_size} bytes)")
    return bad_in, bad_other


def build_view(view: Path, rows) -> None:
    if view.exists():
        if not (view / MARK_VIEW).is_file():
            sys.exit(f"[regen] {view} exists and was not made by this script; "
                     "remove it or choose another --out")
        shutil.rmtree(view)
    view.mkdir(parents=True)
    (view / MARK_VIEW).write_text("scratch layout built by regen_main_floats.py\n")
    for r in rows:
        if r["staged_as"] == NOT_STAGED:
            continue
        dst = view / r["staged_as"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / r["public_path"], dst)
    for d in LANDING:
        (view / d).mkdir(parents=True, exist_ok=True)
    code = view / "code_HyEm" / "exp_basic"
    code.mkdir(parents=True, exist_ok=True)
    for name in GENERATORS + IMPORTED:
        shutil.copyfile(HERE / name, code / name)


def run_generators(view: Path) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO / "src")] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("CAST_TEMPORAL", None)      # would redirect run_of() to another tree
    for name in GENERATORS:
        script = view / "code_HyEm" / "exp_basic" / name
        print(f"[regen] running {name}", flush=True)
        p = subprocess.run([sys.executable, "-B", str(script)], cwd=view, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout.splitlines():
            print(f"        {line}")
        if p.returncode != 0:
            sys.exit(f"[regen] {name} failed with exit status {p.returncode}")


def collect(view: Path, out: Path) -> list[str]:
    got = []
    for src, dst, pattern in COLLECT:
        (out / dst).mkdir(parents=True, exist_ok=True)
        for f in sorted((view / src).glob(pattern)):
            shutil.copyfile(f, out / dst / f.name)
            got.append(f"{dst}/{f.name}")
    return got


def compare(out: Path, got: list[str]) -> int:
    expected = {}
    for line in EXPECTED.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            expected[name.strip().lstrip("*")] = digest
    failed = allowed = 0
    for name in sorted(set(expected) | set(got)):
        soft = name.startswith(VERSION_DEPENDENT)
        if name.startswith(NOT_COMPARED):
            verdict, bad = "not compared", False
        elif name not in got:
            verdict, bad = "NOT PRODUCED", True
        elif name not in expected:
            verdict, bad = "no expected hash", False
        elif sha256(out / name) == expected[name]:
            verdict, bad = "identical", False
        elif soft:
            verdict, bad, allowed = "differs, allowed", False, allowed + 1
        else:
            verdict, bad = "DIFFERS", True
        failed += bad
        print(f"[check] {verdict:<16} {name}")
    if allowed:
        print(f"[check] {allowed} figure file(s) differ from the recorded bytes and are not counted "
              "as failures: they embed the Matplotlib version and its rendering "
              "(recorded with 3.10.8); the values they plot are the fig2_*.csv files above")
    return failed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(REPO / "regen_out"),
                    help="output directory (default: <checkout>/regen_out)")
    ap.add_argument("--no-check", action="store_true",
                    help="do not compare against results/regen_expected.sha256")
    ap.add_argument("--allow-changed-inputs", action="store_true",
                    help="run even if an input of the generators differs from the map, "
                         "e.g. on CSVs you recomputed; a missing input is still an error")
    a = ap.parse_args()
    out = Path(a.out).resolve()

    if out.exists() and any(out.iterdir()) and not (out / MARK_OUT).is_file():
        sys.exit(f"[regen] {out} is not empty and was not made by this script; "
                 "choose another --out")
    rows = read_map()
    n_in = sum(r["staged_as"] != NOT_STAGED for r in rows)
    n_other = len(rows) - n_in
    bad_in, bad_other = check_files(rows)
    where = INPUT_MAP.relative_to(REPO)
    if bad_other:
        print(f"[regen] warning: {len(bad_other)} of the {n_other} other shipped files "
              f"(not read by the generators) do not match {where}:")
        for b in bad_other:
            print(f"        {b}")
        print("[regen] warning: the run goes on; the tables do not depend on these files")
    if bad_in:
        print(f"[regen] {len(bad_in)} of the {n_in} inputs of the generators do not match "
              f"{where}:")
        for b in bad_in:
            print(f"        {b}")
        if not a.allow_changed_inputs or any(b.startswith("missing") for b in bad_in):
            print("[regen] stopped before running any generator")
            return 2
        print("[regen] continuing on changed inputs (--allow-changed-inputs); "
              "the outputs are not expected to match the manuscript's")
    elif bad_other:
        print(f"[regen] the {n_in} inputs of the generators match {where}")
    else:
        print(f"[regen] {len(rows)} files match {where} "
              f"({n_in} inputs of the generators, {n_other} other shipped files)")

    out.mkdir(parents=True, exist_ok=True)
    (out / MARK_OUT).write_text("written by exp_basic/regen_main_floats.py\n")
    if (out / "main").exists():
        shutil.rmtree(out / "main")
    view = out / "_view"
    build_view(view, rows)
    run_generators(view)
    got = collect(view, out)
    print(f"[regen] {len(got)} files written under {out}")
    if a.no_check:
        return 0
    import matplotlib
    print(f"[check] against {EXPECTED.relative_to(REPO)} "
          f"(Matplotlib here: {matplotlib.__version__})")
    failed = compare(out, got)
    print("[check] all exact checks passed" if not failed
          else f"[check] {failed} exact check(s) FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
