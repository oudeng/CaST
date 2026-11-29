#!/usr/bin/env python
"""T24.2 -- audit every numeric literal in the prose against the provenance.

The third-round review's root finding: tables and figures are generated from the
CSVs, so they are right; prose is delivered and checked by hand, so it drifted.
The introduction still carried a superseded contribution triple that a Phase 17
`str.replace()` had silently failed to update -- and the check at the time only
confirmed the old value was gone, not that the new one had landed.

So this closes the loop the other way round: take the numbers as they appear in
the prose and make each one resolve to a provenance row.

  matches a `current` row       -> pass
  matches only `superseded`     -> FAIL, naming what replaced it
  matches nothing               -> FAIL, unregistered
  on the whitelist              -> skipped, with the reason recorded

The whitelist is data, in prose_number_whitelist.json beside this file, and is
version-controlled: an exemption nobody can see is how numbers stop being checked.

A literal matches a provenance value when the value, rounded to the literal's own
number of decimals, equals it. Prose writes 0.983 for 0.98346; requiring exact
equality would fail every rounded figure, and comparing at full precision would
pass anything.

    cd code_HyEm && python exp_basic/t241_prose_numbers.py [--surface main|sm|letter|letter_r2]

Writes reports/phase24/prose_number_audit.csv.
"""
from __future__ import annotations

import argparse
import hashlib as _hl
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# T49.1: the repository path used to be typed here, which made this script
# unrunnable anywhere else -- the third-round review package shipped it with a
# README promising it could be run, and it could not. It now takes --root (or
# CAST_ROOT), and the argument is consumed here so a script's own argparse never
# sees it. The literal below is only the fallback for running inside the repo.
def _resolve_root() -> Path:
    import os
    for i, a in enumerate(list(sys.argv)):
        if a == "--root" and i + 1 < len(sys.argv):
            v = sys.argv[i + 1]
            del sys.argv[i:i + 2]
            return Path(v).resolve()
        if a.startswith("--root="):
            v = a.split("=", 1)[1]
            del sys.argv[i]
            return Path(v).resolve()
    if os.environ.get("CAST_ROOT"):
        return Path(os.environ["CAST_ROOT"]).resolve()
    return Path(__file__).resolve().parents[2]


ROOT = _resolve_root()
MAIN = ROOT / "paper_JBHI_R1" / "main" / "sections"
SM = ROOT / "paper_JBHI_R1" / "SM" / "sections"
LETTER = ROOT / "submission" / "03_response" / "JBHI-00881-2026_R1_response.md"
# The second-round letters are a surface of
# their own, `letter_r2`: the response and the cover letter. The surface
# `letter` above stays the submitted R1 response -- an archive file
# whose verdicts this change must not move -- so nothing that reads `letter`
# sees the new files. The gate rule is the R1 letter's (in_scope): a value no
# provenance row matches and a quantity written as an English word go to a
# person; the rest is confirmed in one batch. A file that does not exist is left
# out of the surface rather than failing the run.
LETTER_R2_FILES = (ROOT / "submission" / "03_response" / "JBHI-00881-2026_R2_response.md",
                   ROOT / "submission" / "00_cover_letter" / "cover_letter_R2.md")
PROV = ROOT / "reports" / "phase24" / "claims_provenance_v2.csv"
WL = Path(__file__).resolve().parent / "prose_number_whitelist.json"
OUT = ROOT / "reports" / "phase24"

LAST_RUN: dict = {}

# Regions that are not prose claims: citations, labels, cross-references, the
# revision markers, maths that names a symbol rather than a measurement, and
# anything inside a comment.
STRIP = [
    (re.compile(r"(?m)^\s*%.*$"), " "),                     # comment lines
    (re.compile(r"\\(?:cite|ref|eqref|label|autoref)\{[^}]*\}"), " "),
    (re.compile(r"\\revised\[[^]]*\]"), " "),
    (re.compile(r"\\(?:input|include|includegraphics)(?:\[[^]]*\])?\{[^}]*\}"), " "),
    (re.compile(r"\\url\{[^}]*\}"), " "),
    (re.compile(r"\\texttt\{[^}]*\}"), " "),
    # NUM refuses a digit that follows a letter, so a
    # number glued to \pm -- "$\pm0.047$" -- was never tokenised, never audited and
    # never signed. Separate the two. Only \pm is handled here on purpose: the same
    # gap swallows numbers glued to \le, \approx and \times (nine more on the live
    # surfaces when this was added), and opening those is a sign-off round of its own.
    (re.compile(r"\\pm(?=[\d.])"), r"\\pm "),
]

NUM = re.compile(r"(?<![\w.])([+-]?\d{1,3}(?:[,{]?,?\}?\d{3})*(?:\.\d+)?)(?![\w])")

# T58.5 -- a quantity spelled out in English is invisible to NUM, and Phase 55
# changed "$13$" to "$12$" in section VI while "thirteen of thirty-six" survived
# in the response letter for two more phases because of exactly that. The cut is
# by MAGNITUDE, not by a list of words that burned us: `one` .. `six` are 552 of
# the 596 English numerals in this paper and are almost never quantities ("the
# one a curated ontology poses", "Two comparisons matter"), while `seven` and
# above are 44 and are almost always quantities. A word carries no precision, so
# these can never be matched against a provenance value -- they go to a person
# or they go nowhere.
_TENS = "twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
_UNITS = "one|two|three|four|five|six|seven|eight|nine"
WORD_NUM = re.compile(
    r"\b((?:" + _TENS + r")(?:[-\u2013 ](?:" + _UNITS + r"))?"
    r"|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen"
    r"|seventeen|eighteen|nineteen|hundred|thousand|dozen)\b", re.I)


def load_whitelist() -> list[dict]:
    if WL.exists():
        return json.loads(WL.read_text(encoding="utf-8"))
    return []


def clean(txt: str) -> str:
    for pat, rep in STRIP:
        txt = pat.sub(rep, txt)
    return txt


def mask(txt: str) -> str:
    """The strip rules applied as a same-length substitution, so every surviving
    character keeps its offset in the original file. `clean` collapses; this does
    not. Used only to recover the line a literal sits on."""
    for pat, _ in STRIP:
        txt = pat.sub(lambda m: " " * len(m.group(0)), txt)
    return txt


def _lines(txt: str) -> list[tuple[str, int]]:
    """(literal, line) for the same matches literals() finds, in the same order."""
    m = mask(txt)
    out = []
    for x in NUM.finditer(m):
        raw = x.group(1)
        try:
            float(raw.replace(",", "").replace("{", "").replace("}", ""))
        except ValueError:
            continue
        out.append((raw, txt.count("\n", 0, x.start()) + 1))
    return out


def word_literals(txt: str) -> list[tuple[str, int, int, str]]:
    """(word, line, occurrence, context) for every English numeral of seven or
    more. Offsets come from the same-length mask, so the line is the real line."""
    m = mask(txt)
    out, seen = [], {}
    for x in WORD_NUM.finditer(m):
        w = x.group(1).lower().replace("\u2013", "-").replace(" ", "-")
        seen[w] = seen.get(w, 0) + 1
        ctx = " ".join(m[max(0, x.start() - 110):x.end() + 110].split())
        out.append((w, txt.count("\n", 0, x.start()) + 1, seen[w], ctx))
    return out


def literals(txt: str) -> list[tuple[str, float, int, str, str, str, int, int, str]]:
    """(as_written, value, decimals, wide_ctx, near_ctx, prefix, line, occ, suffix).

    T55.2: `prefix` is the text immediately before the number and `occ` is which
    occurrence of that literal this is within the file. The first exists because
    a whitelist rule that fires on a +-40 character window exempts every number
    that happens to sit near "Hits@10", measurements included. The second exists
    because keying the sign-off queue on (file, literal) collapses repeats, and
    signing one row then signs a second sentence nobody read.
    """
    out = []
    flat = " ".join(clean(txt).split())
    seen: dict[str, int] = {}
    for m in NUM.finditer(flat):
        raw = m.group(1)
        norm = raw.replace(",", "").replace("{", "").replace("}", "")
        try:
            v = float(norm)
        except ValueError:
            continue
        dec = len(norm.split(".")[1]) if "." in norm else 0
        seen[raw] = seen.get(raw, 0) + 1
        # two windows: a wide one to corroborate which claim this is, and a
        # narrow one for the whitelist -- "Table~III" three lines away must not
        # exempt a measurement from being checked
        out.append((raw, v, dec,
                    flat[max(0, m.start() - 200):m.end() + 140],
                    flat[max(0, m.start() - 40):m.end() + 40],
                    # T67.1: 48, not 16. The anchor is the `$` in the rule, not
                    # the window: a pattern still has to END where the number
                    # begins, so a longer window only lets a pattern reach back
                    # over a set literal like `\theta\in\{0.5,1,2,` -- it cannot
                    # turn into a proximity match. The discipline that keeps that
                    # true is that rules may not use unbounded wildcards; the
                    # ones that reach back use bounded classes ([\d.,\s]*).
                    flat[max(0, m.start() - 48):m.start()],
                    0, seen[raw],
                    # T67.1: the text immediately AFTER the number. `prefix`
                    # already anchors on the left; a unit or a closing brace
                    # ("4.3\,GiB", "sm:geometry}") only identifies the number
                    # when it abuts it on the right, and there was no way to say
                    # so. Without it, every unit-bearing rule had to be written
                    # as a `context` window, which is how 36 literals came to be
                    # exempt for sitting near the word "memory".
                    flat[m.end():m.end() + 16]))
    # the line comes from a second pass that preserves offsets; the two passes
    # must see the same literals in the same order or neither can be trusted
    ln = _lines(txt)
    if [a for a, _ in ln] == [r[0] for r in out]:
        out = [r[:6] + (ln[i][1], r[7], r[8]) for i, r in enumerate(out)]
    else:
        raise SystemExit("[abort] the collapsed and offset passes disagree; "
                         "the line numbers would be wrong")
    return out


# T51.4: the auditor matches a literal against provenance rows by value plus
# context, and in Phase 50 it passed the abstract's +0.053 by matching it to the
# validation-test gap the traversal channel exposed -- a different quantity
# entirely. No amount of tuning fixes that: the auditor cannot tell whether a
# number is being *used correctly in this sentence*. So for the three places
# where a wrong number does the most damage, the verdict is downgraded to
# needs-signoff and a person has to say, in a file, that they checked it. The
# point is not a cleverer auditor; it is admitting where it is unreliable and
# handing that part back to a human, with a trace.
# T52: section VI joins them. Phase 52 found the newly corrected ladder figures
# passing there on a match to an unrelated fusion contrast -- the same failure the
# gate exists for, on the very numbers we had just fixed.
STRICT_FILES = {"00_abstract.tex", "01_intro.tex", "08_conclusion.tex",
                "06_results.tex"}
SIGNOFF = ROOT / "reports" / "phase51" / "signoff.csv"
# Signatures whose number a later patch replaced. signoff.csv itself is
# never edited for this; the annotation lives beside it.
SUPERSEDED = ROOT / "reports" / "phase51" / "signoff_superseded.csv"


def superseded_keys() -> set:
    """(location, literal, occurrence) of every signature annotated as superseded."""
    if not SUPERSEDED.exists():
        return set()
    d = pd.read_csv(SUPERSEDED, dtype=str, keep_default_na=False)
    return {(r.location, r.literal, int(r.occurrence)) for r in d.itertuples()}


# T64.1 -- quantities that stay in the human queue even after they resolve.
#
# Registering a number normally retires it from the gate: `in_scope` keeps only
# `unregistered` and `word` on the supplement and the letter. For the geometry
# triple that retirement would be exactly backwards. It is the quantity with the
# worst history in the project -- corrected in Phase 57, three more sites found
# in Phase 60, declared finished in Phase 62, and a sixth site found in the
# README by a reader who had never seen the repository. Adding a check to it in
# Phase 64 and letting the check remove it from human review would trade the one
# form of scrutiny that has actually caught it for the one that never has.
#
# What the registration buys is future drift: change the CSV and the derived
# bound moves and the prose is flagged. What it does not buy is this round's
# confirmation. So the pin, and the reason, in the file.
PINNED = {
    "0.032": "geometry bound; three matrices bound it and only one is quoted",
    "0.078": "capacity low end; same sentence as the geometry bound",
    "0.364": "capacity high end; was 0.365 on six surfaces until Phase 63",
    "0.045": "stratum bound; comes from a different matrix than the same "
             "sentence's aggregate bound",
    "0.033": "patch 65-1: that other matrix's own aggregate bound, disclosed so "
             "a reader reproducing 0.045 is not surprised by it",
}


def in_scope(surface: str, fname: str, kind: str, literal: str = "") -> bool:
    """T59.2 -- which literals the human gate covers, graded by surface.

    Taking every number in the supplement would put the queue past four hundred
    items and nobody would read it; taking none leaves the class that has twice
    hidden a stale value. So:

      main    the four sections above, in full -- unchanged
      sm      only the two classes that cannot be checked any other way: a value
              no provenance row matches, and a quantity written as an English
              word. The rest of the supplement resolves to `current` rows and is
              covered by the superseded/unregistered failure modes.
      letter  T60.2: the same rule as the supplement, not everything. Both stale
              values ever found in the letter (`thirteen`, and the +0.020/+0.053
              pair) were the SAME quantity disagreeing with the main text, and
              t601_cross_surface.py now checks that class directly and has been
              shown to catch both. Putting 111 more rows in front of a person to
              catch what a comparison catches is how a queue stops being read.
    """
    if literal in PINNED and surface in ("main", "sm", "letter", "letter_r2"):
        return True
    if surface == "main":
        return fname in STRICT_FILES
    # letter_r2: the R1 letter's rule
    if surface in ("sm", "letter", "letter_r2"):
        return kind in ("unregistered", "word")
    return False


def sentence_sha(surface: str, fname: str, line: int, lit: str) -> str:
    """T92.1: the identity of the sentence a signature was given to."""
    return _hl.sha256(sentence(surface, fname, line, lit)
                      .encode("utf-8")).hexdigest()[:16]


def signed_off() -> tuple[set, dict]:
    """T55.2(c): keyed on the occurrence, not on (file, literal). Four literals
    appear twice in 06_results.tex, and under the old key signing one of them
    signed a second sentence nobody had read.

    T92.1: also return what each signature was given to. `signoff.csv` used to
    record only (file, literal, occurrence, confirmed_by), which says a person
    approved a number but not which words surrounded it. Phase 91 measured the
    cost of that on the export side: of 287 rows an anchor resolved by line, 47
    sat in a sentence that had been rewritten since signing, 11 of them in an
    abstract redrafted three times. On the ledger side the same drift is worse,
    because nothing downstream looks at the sentence again -- the row simply
    keeps passing. The sha binds the two."""
    if not SIGNOFF.exists():
        return set(), {}
    # dtype is not optional here. Every literal in the column parses as a
    # number, so pandas infers float64 and `100` comes back as `100.0`,
    # `+0.013` as `0.013`. Those keys then miss, and the signature silently
    # does not count -- for integers and for every signed delta, which is most
    # of what the abstract and results sections quote. The defect predates the
    # binding and never fired only because `confirmed_by` was empty in every
    # run; t921 caught it on the first run that had signatures in it.
    d = pd.read_csv(SIGNOFF, dtype={"literal": str})
    occ = d.occurrence if "occurrence" in d.columns else pd.Series(1, index=d.index)
    sha = (d.signed_sentence_sha if "signed_sentence_sha" in d.columns
           else pd.Series("", index=d.index))
    keys, bound = set(), {}
    for f, l, o, c, h in zip(d.location if "location" in d.columns else d.file,
                             d.literal, occ, d.confirmed_by, sha):
        if str(c).strip() in ("", "nan"):
            continue
        k = (str(f), str(l), int(o))
        keys.add(k)
        if str(h).strip() not in ("", "nan"):
            bound[k] = str(h).strip()
    return keys, bound


def surfaces(which: str | None) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    if which in (None, "main"):
        out["main"] = {p.name: p.read_text(encoding="utf-8")
                       for p in sorted(MAIN.glob("*.tex"))}
    if which in (None, "sm"):
        out["sm"] = {p.name: p.read_text(encoding="utf-8")
                     for p in sorted(SM.glob("*.tex"))}
    if which in (None, "letter"):
        out["letter"] = {LETTER.name: LETTER.read_text(encoding="utf-8")}
    if which in (None, "letter_r2"):
        r2 = {p.name: p.read_text(encoding="utf-8") for p in LETTER_R2_FILES if p.exists()}
        if r2:
            out["letter_r2"] = r2
    return out


# T92.1: moved here from t722 so that t241 can compute the sentence a
# signature was given to. t722 imports t241, so the function could not stay
# there without a cycle. t722 re-exports it; its output is unchanged.
def sentence(surface: str, fname: str, line: int, lit: str) -> str:
    """The whole sentence around the literal, located by character offset."""
    txt = surfaces(None).get(surface, {}).get(fname)
    if txt is None:
        return ""
    lines = txt.splitlines()
    i = min(max(int(line) - 1, 0), len(lines) - 1)
    start = sum(len(x) + 1 for x in lines[:i])
    j = txt.find(lit, start, start + len(lines[i]) + 1)
    if j < 0:
        j = txt.find(lit, start)
    if j < 0:
        # English numerals are capitalised when they open a sentence, and the
        # audit records them lower-case. A case-sensitive miss here would fall
        # back to the line start and pair the word with a neighbouring sentence
        # -- the Phase 53 defect exactly, arriving through the word-numeral pass
        # instead of the digit pass.
        low = txt.lower()
        j = low.find(lit.lower(), start)
        if j < 0:
            j = low.find(lit.lower())
    if j < 0:
        j = start
    return _span(txt, j)


# T74.5: a full stop is not a sentence end when it belongs to an abbreviation.
# The first pass split at "Sec." and handed the reviewer sentences that stopped
# exactly where the pointer they had to judge began -- eighteen rows, every one
# of them a number whose meaning depends on the section it cites. Same root as
# the Phase 72 `Sixty` defect: the sentence boundary rule was too naive to be
# trusted with a list a person signs.
ABBREV = ("sec", "secs", "fig", "figs", "eq", "eqs", "tab", "no", "nos", "vs",
          "cf", "ref", "refs", "st", "inc", "ltd", "resp", "approx", "ca",
          "suppl", "sm", "al", "e.g", "i.e", "dr", "prof")


def _is_end(txt: str, k: int) -> bool:
    """Is the stop at txt[k] a sentence end rather than an abbreviation?"""
    head = txt[max(0, k - 12):k].split()
    if head and head[-1].strip("(<[").lower() in ABBREV:
        return False
    # a single capital before the stop is an initial ("J. Smith"), not an end
    return not (head and len(head[-1]) == 1 and head[-1].isupper())


def _span(txt: str, j: int) -> str:
    lo, k = 0, j
    while k > 0:
        k = max(txt.rfind(c, 0, k) for c in (". ", ".\n", "? ", "! "))
        if k < 0:
            break
        if _is_end(txt, k):
            lo = k + 1
            break
    hi, k = len(txt), j
    while True:
        nxt = [x for x in (txt.find(c, k) for c in (". ", ".\n", "? ", "! "))
               if x > 0]
        if not nxt:
            break
        k = min(nxt)
        if _is_end(txt, k):
            hi = k
            break
        k += 1
    return " ".join(txt[lo:hi + 1].split())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--surface", choices=["main", "sm", "letter", "letter_r2"])
    ap.add_argument("--strict-sections", action="store_true",
                    help="in the abstract, introduction and conclusion, a match "
                         "against a current row is not enough: the verdict becomes "
                         "needs-signoff until a human records the confirmation in "
                         "reports/phase51/signoff.csv")
    ap.add_argument("--dry-run", action="store_true",
                    help="count only; do not rewrite prose_number_audit.csv")
    ap.add_argument("--show", type=int, default=40,
                    help="how many failures to print")
    args = ap.parse_args()

    prov = pd.read_csv(PROV)
    cur = prov[prov.status == "current"]
    sup = prov[prov.status != "current"]
    wl = load_whitelist()

    SIGNED, SIGNED_SHA = (signed_off() if args.strict_sections else (set(), {}))
    STALE: set = set()
    UNBOUND: set = set()

    def is_signed(fname: str, raw: str, occ: int, surface: str, line: int) -> bool:
        """A signature counts only if the sentence still reads as it read then.

        The sha is recomputed from the *current* line, not from the line stored
        in signoff.csv: that stored line drifts with every edit above it, and
        sentence() would then fall back to a whole-file search and hash some
        other sentence -- a false stale, which is the same class of error as
        the false match it exists to prevent."""
        k = (fname, raw, occ)
        if k not in SIGNED:
            return False
        want = SIGNED_SHA.get(k)
        if not want:
            UNBOUND.add(k)          # signed before T92.1; nothing to compare
            return True
        if sentence_sha(surface, fname, line, raw) == want:
            return True
        STALE.add(k)
        return False

    # T67.1 -- `context` is gone as a stand-alone key.
    #
    # It matched anywhere in a +-40 character window, so the rule that fires had
    # no relationship to the number it exempted: Phase 66 found `32` (a measured
    # d* threshold) and `5.68` (one of three seeds) both exempted as "lexical
    # stratum share, given in SM S15", because that rule's pattern contains
    # `64|68` and those sentences happen to contain other numbers. The reason
    # field said one thing and the match said another, and nothing compared them.
    #
    # The three keys below are all ANCHORED -- each one can only be satisfied by
    # text that abuts the literal, so "the reason points at this number" holds by
    # construction rather than by hope:
    #
    #   prefix   pattern must END where the number begins   "$d=" in "$d=256$"
    #   suffix   pattern must BEGIN where the number ends   "\,GiB" in "4.3\,GiB"
    #   inside   the number sits within \ref{}/\label{}/\cite{} braces
    #
    # `context` survives only as a NARROWING key alongside one of the three: it
    # can make a rule fire less often, never more.
    KEYS = ("value", "prefix", "suffix", "inside", "max", "min")

    INSIDE = re.compile(r"\\(?:ref|Cref|eqref|autoref|label|cite[a-z]*)\{[^}]*$")

    def whitelisted(v, raw, ctx, pre, post, surface):
        for e in wl:
            if "value" in e and abs(v - float(e["value"])) > 1e-9:
                continue
            if "context" in e and not re.search(e["context"], ctx, re.I):
                continue
            # T55.2(b): `prefix` must match the text ENDING at the number, not a
            # window around it. The metric-name rule used `context`, so every
            # measurement written near "Hits@10" was exempted -- including the
            # three traversal levels the abstract and the introduction argue
            # from, which had therefore never reached any verdict.
            # the group matters: alternation binds looser than the anchor, so
            # `a|b$` would leave `a` free to match anywhere in the prefix
            if "prefix" in e and not re.search(f"(?:{e['prefix']})$", pre, re.I):
                continue
            if "suffix" in e and not re.match(f"(?:{e['suffix']})", post, re.I):
                continue
            if "inside" in e and not INSIDE.search(pre):
                continue
            if "surface" in e and e["surface"] != surface:
                continue
            if "max" in e and v > float(e["max"]):
                continue
            if "min" in e and v < float(e["min"]):
                continue
            if not any(k in e for k in KEYS):
                continue
            return e.get("reason", "whitelisted")
        return None

    # A value alone does not identify a claim. The first version of this script
    # matched on value only, and a superseded ancestor-F1 of 0.247 "passed" by
    # colliding with an unrelated confidence bound in another table -- the audit
    # was vacuous for exactly the bug class it exists to catch. So a candidate
    # row must also be corroborated by the surrounding sentence.
    TOKENS = {
        "ancestor": ["ancestor"], "recall": ["recall"], "latency": ["latency", "ms"],
        "memory": ["memory", "gib", "index size"], "pool": ["pool", "candidate"],
        "temporal": ["temporal", "release", "new concept"],
        "taxoexpan": ["taxoexpan", "taxonomy-expansion"],
        "hits10": ["hits@10", "parent hits"], "weight": ["weight", "constant"],
        "k1": ["bm25", "k_1", "k1"], "mrr": ["mrr"], "retention": ["retention", "q-e"],
        "bootstrap": ["bootstrap", "interval"], "seed": ["seed"],
        "curvature": ["curvature", "lorentz", "euclidean", "geometry"],
        # T64.1: the corroboration vocabulary had no term for the capacity axis,
        # so a correctly registered capacity bound could not be corroborated by
        # the very sentence that quotes it -- the registration would resolve in
        # the introduction and the letter (which say "Parent Hits@10") and fail
        # in the abstract and SM S4 (which do not). Not a threshold change: the
        # word scores only when it is in BOTH the claim and the sentence.
        "capacity": ["capacity", "equal-capacity", "dimension"],
        "multi_parent": ["multi-parent", "parents"],
    }
    ONTS = ["hpo", "do", "go"]
    PROTOS = ["inductive", "edge_holdout", "edge holdout", "full", "temporal"]

    def score(row, ctx_l):
        """How much the sentence corroborates this particular provenance row."""
        s = 0
        claim_l = str(row.claim).lower()
        # a curated claim names what it is; a bulk-registered cell is a column
        # name in brackets and says almost nothing
        s += 0 if "[" in claim_l else 3
        o = str(row.ontology).lower()
        if o in ONTS and re.search(rf"\b{o}\b", ctx_l):
            s += 2
        p = str(row.protocol).lower().replace("_", " ")
        if p and p != "nan" and p in ctx_l:
            s += 2
        for key, words in TOKENS.items():
            in_claim = key in claim_l or any(w in claim_l for w in words)
            in_ctx = any(w in ctx_l for w in words)
            if in_claim and in_ctx:
                s += 3
            elif in_claim and not in_ctx:
                s -= 1
        return s

    def hits(frame, v, dec, ctx=""):
        r = frame.value.round(dec)
        cand = frame[(r == round(v, dec)) | (r == round(-v, dec))]
        if not len(cand) or not ctx:
            return cand
        ctx_l = ctx.lower()
        sc = cand.apply(lambda row: score(row, ctx_l), axis=1)
        cand = cand.assign(mscore=sc).sort_values("mscore", ascending=False)
        # require the sentence to corroborate the row, not merely permit it
        return cand[cand.mscore >= 3]

    recs = []
    for surface, files in surfaces(args.surface).items():
        for fname, txt in files.items():
            for raw, v, dec, ctx, near, pre, line, occ, post in literals(txt):
                where = {"surface": surface, "file": fname, "line": line,
                         "literal": raw, "occurrence": occ, "value": v}
                strict = args.strict_sections and in_scope(surface, fname, "matched", raw)
                # T64.1: the pin outranks the whitelist. Two of the four pinned
                # quantities were being exempted, and both exemptions were
                # proximity accidents rather than judgements: `0.045` sits next
                # to "$d=256$" so the embedding-dimension rule claimed it, and
                # the letter's `0.078 -> 0.364` sits next to "(Sec. VI-I, SM S7)"
                # so the structural-pointer rule claimed both ends -- while
                # `0.032`, three words earlier in the SAME sentence, was far
                # enough from the pointer to stay in the queue. A quantity that
                # is exempt or not depending on where it falls in a sentence is
                # not exempt on the merits.
                why = whitelisted(v, raw, near, pre, post, surface)
                if why and raw in PINNED:
                    why = None
                if why:
                    recs.append({**where, "verdict": "skip", "matched": "",
                                 "detail": why, "context": ctx})
                    continue
                # T30.2: report the candidate set, not the single best row.
                # Phases 28 and 29 both flagged superseded literals that were
                # nothing of the kind -- a correct current row existed and the
                # scorer had simply preferred a same-valued row from a superseded
                # system. Keeping only the winner turned that into a false
                # positive, and could equally hide a real one behind a
                # coincidental current match.
                h = hits(cur, v, dec, ctx)
                s = hits(sup, v, dec, ctx)
                n_cur, n_sup = len(h), len(s)
                top_cur = float(h.mscore.iloc[0]) if n_cur else None
                top_sup = float(s.mscore.iloc[0]) if n_sup else None
                cands = "; ".join(
                    f"{r.claim_id}({r.mscore}){'*' if r.status == 'current' else '~'}"
                    for r in list(h.head(3).itertuples()) + list(s.head(3).itertuples()))
                if n_cur:
                    # a superseded row that outscores every current one is worth
                    # seeing, but it is a warning, not a failure: the value does
                    # resolve to something current
                    warn = n_sup and top_sup > top_cur
                    recs.append({**where,
                                 "verdict": (
                                     "warn-ambiguous" if warn else
                                     "needs-signoff" if (
                                         strict
                                         and not is_signed(fname, raw, occ,
                                                           surface, line))
                                     else "pass"),
                                 "matched": h.iloc[0].claim_id,
                                 "detail": (f"{h.iloc[0].claim[:70]}"
                                            + (f" | a superseded row scores higher: "
                                               f"{s.iloc[0].claim[:40]}" if warn else "")),
                                 "n_current": n_cur, "n_superseded": n_sup,
                                 "score": top_cur, "candidates": cands,
                                 "context": ctx})
                    continue
                if n_sup:
                    recs.append({**where, "verdict": "superseded",
                                 "matched": s.iloc[0].claim_id,
                                 "detail": f"{s.iloc[0].claim[:70]} -> "
                                           f"{s.iloc[0].superseded_by or 'no replacement recorded'}",
                                 "n_current": 0, "n_superseded": n_sup,
                                 "score": top_sup, "candidates": cands,
                                 "context": ctx})
                    continue
                # T55.2(a): in the strict sections a number with no provenance
                # row at all is the one most likely to be stale -- nothing was
                # recomputed into it and nothing would flag it -- and it was the
                # only class that never reached the human gate. It does now.
                recs.append({**where,
                             "verdict": ("needs-signoff" if (
                                 args.strict_sections
                                 and in_scope(surface, fname, "unregistered", raw)
                                 and not is_signed(fname, raw, occ,
                                                   surface, line))
                                 else "unregistered"),
                             "no_provenance": True, "matched": "",
                             "detail": "no provenance row matches at this precision",
                             "context": ctx})

            # T58.5: quantities written as English words. They carry no
            # precision, so there is nothing to match them against -- the only
            # honest verdicts are "a person checked this" or "nobody has".
            for w, line, occ, ctx in word_literals(txt):
                recs.append({"surface": surface, "file": fname, "line": line,
                             "literal": w, "occurrence": occ, "value": None,
                             "verdict": ("needs-signoff"
                                         if (args.strict_sections
                                             and in_scope(surface, fname, "word", w)
                                             and not is_signed(fname, w, occ,
                                                               surface, line))
                                         else "word-numeral"),
                             "word_numeral": True, "matched": "",
                             "detail": "written as an English numeral; no "
                                       "automatic check is possible",
                             "context": ctx})

    df = pd.DataFrame(recs)
    # T67.0: this script is a generator as well as a check -- it rewrites
    # prose_number_audit.csv on every run, and t601_cross_surface reads that
    # file. Counting what WOULD happen under a different whitelist therefore
    # needs a mode that does not write, or the count leaves the tree in a state
    # nothing else expects. Trap 9 in README section 9, arriving by a new route.
    df["stale_signature"] = [(f, l, o) in STALE for f, l, o
                             in zip(df.file, df.literal, df.occurrence)]
    # T92.1: expose the run's own result so a test can assert on it rather than
    # scraping stdout. Every checker on this project that was verified by its
    # printed line has at some point printed a line that was not what it did.
    global LAST_RUN
    LAST_RUN = {"stale": set(STALE), "unbound": set(UNBOUND),
                "signed": set(SIGNED), "verdicts": df.verdict.value_counts().to_dict()}
    if not args.dry_run:
        OUT.mkdir(parents=True, exist_ok=True)
        df.to_csv(OUT / "prose_number_audit.csv", index=False)
    else:
        c = df.verdict.value_counts().to_dict()
        print("[dry-run] NOTHING WRITTEN. verdict counts: "
              + ", ".join(f"{k}={v}" for k, v in sorted(c.items())))

    print(f"[prose] {len(df)} numeric literals inspected")
    for s in sorted(df.surface.unique()):
        d = df[df.surface == s]
        c = d.verdict.value_counts().to_dict()
        fail = int(c.get("superseded", 0) + c.get("unregistered", 0))
        print(f"   {s:<7} pass={c.get('pass', 0):<5} skip={c.get('skip', 0):<5} "
              f"superseded={c.get('superseded', 0):<4} "
              f"unregistered={c.get('unregistered', 0):<4}  FAIL={fail}")

    bad = df[df.verdict.isin(["superseded", "unregistered"])]
    if len(bad):
        print(f"\n[prose] {len(bad)} failure(s); first {args.show}:")
        for r in bad.head(args.show).itertuples():
            print(f"  {r.verdict:<12} {r.surface}/{r.file}  {r.literal}")
            print(f"       {r.detail[:100]}")
            print(f"       ...{r.context[:120]}...")
    # T30.2 acceptance, per the Phase 28 recommendation: a failure count invites
    # padding, whereas "no superseded value survives anywhere" is what the review
    # actually cares about.
    # A superseded value in a second-round letter fails the same way
    sup_left = df[(df.verdict == "superseded")
                  & df.surface.isin(["main", "letter", "letter_r2"])]
    warns = df[df.verdict == "warn-ambiguous"]
    need = df[df.verdict == "needs-signoff"]
    # T103.2 -- the binding has to apply to EVERY signed row, not only to the
    # ones inside the strict scope. `is_signed` sits behind `in_scope(...)` in
    # each verdict branch and Python short-circuits, so a signed row outside
    # the abstract/introduction/conclusion/results never had its sentence
    # checked: 05_method.tex `0.868` kept counting as signed after this round's
    # edit rewrote the sentence it sits in. t901's `awaiting_keys` did check it,
    # which is why the two disagreed (2 against 3). One rule for all rows.
    def _live(f, l, o, sf, ln) -> bool:
        k = (f, l, o)
        if k not in SIGNED:
            return False
        want = SIGNED_SHA.get(k)
        if not want:
            return True                      # signed before the binding existed
        if sentence_sha(sf, f, int(ln), l) == want:
            return True
        STALE.add(k)
        return False

    _sig = np.array([_live(f, l, o, sf, ln) for f, l, o, sf, ln
                     in zip(df.file, df.literal, df.occurrence,
                            df.surface, df.line)])
    if args.strict_sections:
        print(f"\n[prose] needs-signoff (abstract / introduction / conclusion): {len(need)}")
        for r in need.itertuples():
            print(f"  ?? {r.file} {r.literal}  matched {r.matched}: {str(r.detail)[:70]}")
        print(f"[prose] signed off already: {len(SIGNED)} entr(ies) in "
              f"{SIGNOFF.relative_to(ROOT)}")
        # T92.1: a signature is bound to the sentence it was given to. These
        # two counts are the whole point of the binding; printing them is what
        # turns a silent pass into a visible one.
        print(f"[prose] stale-signature (sentence rewritten since signing): "
              f"{len(STALE)}")
        for k in sorted(STALE)[:args.show]:
            print(f"  !! {k[0]} `{k[1]}` occ={k[2]}  -> back to needs-signoff")
        if UNBOUND:
            print(f"[prose] unbound signatures (no signed_sentence_sha recorded, "
                  f"admitted): {len(UNBOUND)}")
        # A signature whose (file, literal, occurrence) the surfaces no
        # longer print is an orphan: the number it was given to has gone. Counted
        # and named here so it cannot sit unseen in the ledger; reported only, never
        # a gate term, and the exit code does not look at it. An orphan recorded in
        # signoff_superseded.csv (with the patch that replaced it) is annotated.
        _live_keys = set(zip(df.file.astype(str), df.literal.astype(str),
                             df.occurrence.astype(int)))
        _orph = sorted(k for k in SIGNED if k not in _live_keys)
        _ann = superseded_keys()
        print(f"[prose] orphan signatures (literal no longer printed; report only): "
              f"{len(_orph)}, annotated in {SUPERSEDED.relative_to(ROOT)}: "
              f"{sum(k in _ann for k in _orph)}")
        for k in _orph:
            if k not in _ann:
                print(f"  .. {k[0]} `{k[1]}` occ={k[2]}  -- not annotated")
    # T69.6 -- the fifth internal review read our own log and made the point we
    # had not: "six checks passed" proves that no main/letter value hits a known
    # superseded row. It does not prove that every current number has been
    # verified against provenance, and 299 literals in that same run were
    # unregistered. The exit code is unchanged (that is decision 10, still open);
    # what changes is that the summary no longer lets the narrow claim be read
    # as the broad one.
    # T94.1 -- the gate counts what is still AWAITING a signature, so a row that
    # has one does not belong in it. `unregistered` is a statement about
    # provenance ("no row matches at this precision"), not about the human
    # gate: signing such a row moves it from `needs-signoff` to `unregistered`
    # and it kept being counted, so this class could never be cleared no matter
    # how many signatures arrived. The first apply made that visible -- 245 of
    # the 255 unregistered rows are signed, and the gate still read 340 while
    # only 95 rows had nobody's name against them.
    # T98.1 (ruling 29) -- the gate has four terms and Phase 94 taught only one
    # of them to ask "signed?". `warn-ambiguous` and `superseded` kept counting
    # rows the first author had already adjudicated, so 27 adjudications could
    # not move the gate. One predicate now serves all four; adding a fifth
    # class later cannot reintroduce the asymmetry.

    def _open(mask) -> int:
        """How many rows of this class nobody has signed off."""
        return int((np.asarray(mask) & ~_sig).sum())

    _u = (df.verdict == "unregistered").to_numpy()
    unreg = _open(_u)
    _usigned = _u & _sig
    print(f"\n[prose] No known superseded main/letter value:          "
          f"{'PASS' if not len(sup_left) else 'FAIL'}")
    print(f"[prose] Unregistered literals awaiting manual signoff: "
          f"{len(need) + unreg}")
    print(f"[prose]   (of which {int(_usigned.sum())} more are unregistered but "
          f"signed, and {int(_u.sum())} unregistered in total)")
    n_sup = _open(df.index.isin(sup_left.index))
    n_warn = _open(df.index.isin(warns.index))
    _total = len(need) + unreg + n_sup + n_warn
    print(f"[prose] Submission gate:                              "
          f"{'CLOSED' if not _total else 'NOT YET CLOSED'}")
    print(f"[prose]   gate terms, unsigned only: needs-signoff {len(need)} + "
          f"unregistered {unreg} + superseded(main/letter) {n_sup} + "
          f"warn-ambiguous {n_warn} = {_total}")
    print(f"\n[prose] main+letter SUPERSEDED: {len(sup_left)} (acceptance requires 0)")
    print(f"[prose] ambiguous (current matched, a superseded row scored higher): "
          f"{len(warns)} -- warnings, not failures")
    for r in sup_left.itertuples():
        print(f"  !! {r.surface}/{r.file} {r.literal}: {str(r.detail)[:80]}")
        print(f"     candidates: {r.candidates}")
    return 1 if len(sup_left) else 0


if __name__ == "__main__":
    sys.exit(main())
