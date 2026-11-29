#!/usr/bin/env python
"""T60.1 -- the same quantity, stated on two surfaces, with two different values.

Both stale values found by hand in the last ten phases were of exactly this
shape. The letter said `thirteen of thirty-six` for four phases after section VI
had become `12 of 36`; the letter said `+0.020 / +0.053` for the ladder after the
abstract had moved to the recalibrated baseline. Nobody was checking that the
surfaces agree with each other, only that each agreed with the provenance.

T63s -- reports/README.md is a fourth surface. It is the first file a new session
reads, and it is the ONE surface with no other numeric check on it: the `0.365`
that Phase 60 caught in the paper survived another phase in the README because
t202's twenty-eight checks do not cover values. It is scanned but it does NOT
vote on which tokens are rare (see `df` below) -- it is excluded from the review
package by the release rules, and a fingerprint that changed depending on whether
an internal file happened to be present would not survive the trip into the
package. The baseline must mean the same thing in both places.

Two detectors, because neither alone would have caught both:

  claim_id   two literals matched to the same provenance row but written
             differently. Precise, and blind whenever either side is
             `unregistered` -- which is exactly the `12 of 36` case.

  anchor     two sentences on different surfaces sharing at least MIN_ANCHORS
             rare tokens but carrying different numbers. Rare means a token that
             occurs in at most RARE_DF sentences across the three deliverables, so
             "re-scaled gate" and "thirty-six" anchor while "system" does not.
             English numerals are normalised to digits FIRST, so `thirteen` and
             `13` are the same token and the pair is comparable at all.

    cd code_HyEm && python exp_basic/t601_cross_surface.py

T61.1 -- the default run is the routine one, and it does three things in order:

  1. the self-test: write two known-stale values into the letter, confirm both
     are reported, restore the file. This is NOT optional. Phase 60 shipped a
     version of this script whose token indexing was off by one, so it caught
     `thirteen` and silently missed `+0.020`; only the self-test found that. A
     check nobody has seen fail is not a check.
  2. the scan.
  3. a diff against reports/phase61/cross_surface_baseline.csv, so the routine
       reports only what is NEW. All 30 baseline findings now carry an adjudicated
       `reason`: 12 ordering differences (the same values stated in a different order
       or with a different separator), 7 phrase collisions (two sentences sharing rare
       tokens while describing different quantities) and 11 matcher artefacts (an en
       dash read as a minus, a derivation's numerator read as a value, a unit name like
       Hits@10 read as a literal). Until Phase 114 this docstring claimed a 16/8/4 split
       while the `reason` column held two entries: the classification lived in the
       comment and not in the artefact, which is the same shape as the failure this file
       exists to catch. Re-reading them every round is how a
     person starts skipping the list.

    --scan-only     skip the self-test (an earlier version edited the letter
                    in place; see the note at the end)
    --write-baseline  freeze the current findings as the accepted set

Writes reports/phase61/cross_surface.csv and, with --write-baseline,
reports/phase61/cross_surface_baseline.csv.

The R1 response letter is no longer one of the surfaces.

Everything above was written while the letter could still be edited, and the
two stale values this script was built on were both found IN it. The letter has
since been submitted. R2 will change numbers in the manuscript, and each change
would be reported here as a disagreement with a file nobody may touch -- true,
since the R1 letter describes the R1 manuscript, and not an R2 defect. So the
letter is an ARCHIVE file for this script (its source is fixed by the tag
`R1-submitted`, the PDF that was sent by the hash in SUBMITTED.md) and three
things changed:

  * the surfaces come from `live_surfaces()`: t241's, minus `ARCHIVED_SURFACES`,
    plus `LIVE_LETTERS` -- empty today, and where the R2 response letter goes.
    The filter is HERE and not in t241: t241 still audits the letter's own
    signed numbers exactly as before, and `t241.surfaces` is unchanged. The
    letter's rows in t241's audit are dropped before the claim_id detector sees
    them, and the letter no longer votes on which tokens are rare.
  * the self-test no longer writes to the letter. It plants the two historical
    cases -- `thirteen` beside `12`, `+0.020` beside `+0.013` -- as a sentence
    pair in an in-memory copy of one main-text file and one supplement file,
    and scans that copy. Nothing is written anywhere, so there is nothing to
    restore; `--scan-only` still skips the self-test but no longer protects a
    file by doing so. "the three deliverables" above now reads "main text and
    supplement".
  * dropping a surface moves document frequencies, so the baseline had to be
    refrozen once (t241 first, then --write-baseline; see T104.2 below). What
    moved, row by row, was recorded when the change was made.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t241_prose_numbers as t241  # noqa: E402

# T62: the repository path used to be typed here, which is exactly the defect
# Phase 49 found in t241 -- a script the package promised could be run and could
# not. t241 already resolves --root / CAST_ROOT, so borrow its answer rather
# than resolve it twice and risk the two disagreeing.
ROOT = t241.ROOT
OUT = ROOT / "reports" / "phase61"
AUDIT = ROOT / "reports" / "phase24" / "prose_number_audit.csv"
# t241's surface "letter" IS the submitted R1 response letter
# (t241.LETTER). It is an ARCHIVE file -- never edited again, NOT compared here.
# t241 itself keeps scanning it; this set is what keeps it out of this script.
ARCHIVED_SURFACES = {"letter"}
# >>> A NEW RESPONSE LETTER GOES HERE. <<<  Empty today: the R2 letter does not
# exist yet and its file name is not this script's to guess. A path appended
# here is compared against the main text and the supplement by the anchor
# detector and votes on rare tokens, as the R1 letter used to. The claim_id
# detector reads t241's audit, so it sees a new letter only once t241 audits it
# too -- and if t241 is given a new surface for it, that surface arrives through
# `t241.surfaces` by itself and must NOT also be listed here.
# (t1091_sm_pointers.py and t181_ref_audit.py each carry a list of the same
# name; a new live letter belongs in all three.)
LIVE_LETTERS: list[Path] = []
LIVE_LETTER_SURFACE = "letter_live"
# T104.2 -- ordering matters and nothing said so: this file is regenerated by
# t241, and the fingerprint below embeds `where`, which carries line numbers.
# Freeze the baseline BEFORE t241 has re-read edited sources and every finding
# below an inserted line re-fires as "new" on the next run. Phase 104 froze it
# in the wrong order and saw 0 new, then 2 new, with no source change between.
# Run t241 first, then --write-baseline.
RARE_DF = 6          # a token in more than this many sentences anchors nothing
MIN_ANCHORS = 2      # two rare tokens in common before two sentences are paired
SENT_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\\$\d])")
STOP = set("""the a an and or of to in on for with that this these those is are was were
be been by as at from it its their our we us they them not no than then so such which
where when what how why can may might will would should could have has had do does did
under over between within without into onto about across each every both all any some
one two three four five six seven eight nine ten first second third same other another
""".split())
WORD2NUM = {"seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
            "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
            "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
            "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
            "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000}
UNIT = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
        "eight": 8, "nine": 9}


def to_digits(text: str) -> str:
    """`thirteen` -> `13`, `thirty-six` -> `36`. Without this the two surfaces
    cannot even be compared on the one case we know has happened."""
    def sub(m):
        w = m.group(0).lower().replace("–", "-")
        if "-" in w:
            a, b = w.split("-", 1)
            if a in WORD2NUM and b in UNIT:
                return str(WORD2NUM[a] + UNIT[b])
        return str(WORD2NUM.get(w, m.group(0)))
    return t241.WORD_NUM.sub(sub, text)


# T63b -- the phrase key is built from whitespace-separated tokens, and the
# README writes `**0.078→0.364**` as ONE of them while the abstract writes
# `from $0.078$ to $0.364$`. The two then share no key and the pair is invisible
# -- which is exactly how the injection test of the new README surface failed
# the first time it was run. Separating the markdown and CJK glue from the
# numbers, and reading the arrow as the word it stands for, makes the two forms
# comparable. The three LaTeX surfaces are unaffected: none of these characters
# occurs in them next to a number.
GLUE = re.compile(r"(\*\*|→|->|｜|；|、|，|（|）|\||:)")


def sentences(surface: str, name: str, txt: str):
    flat = GLUE.sub(lambda m: " to " if m.group(0) in ("→", "->") else " ",
                    t241.clean(txt))
    flat = to_digits(" ".join(flat.split()))
    parts, prev = [], 0
    for m in SENT_END.finditer(flat):
        parts.append((prev, flat[prev:m.start() + 1]))
        prev = m.end()
    parts.append((prev, flat[prev:]))
    return [{"surface": surface, "file": name, "text": s.strip()}
            for _, s in parts if s.strip()]


def tokens(s: str):
    nums = {m.group(1) for m in t241.NUM.finditer(s)}
    words = {w for w in re.findall(r"[a-z][a-z\-]{3,}", s.lower()) if w not in STOP}
    return words | nums, nums


def _val(lit):
    try:
        return float(str(lit).replace(",", "").replace("{", "").replace("}", ""))
    except ValueError:
        return None


def _dec(lit):
    t = str(lit).replace(",", "").replace("{", "").replace("}", "")
    return len(t.split(".")[1]) if "." in t else 0


def conflict(a, b) -> bool:
    """Two literals conflict when they disagree at the COARSER of the two
    precisions. `+0.056` vs `0.056` is presentation; `0.11` vs `0.105` is the
    same number quoted to two decimals; `12` vs `13` is a conflict."""
    va, vb = _val(a), _val(b)
    if va is None or vb is None:
        return str(a) != str(b)
    d = min(_dec(a), _dec(b))
    return round(va, d) != round(vb, d)


def by_claim(au: pd.DataFrame):
    """Detector 1: one provenance row, two literals that disagree in value."""
    d = au[(au.matched.astype(str) != "") & (au.matched.notna())
           & au.verdict.isin(["pass", "needs-signoff", "warn-ambiguous"])]
    out = []
    for cid, g in d.groupby("matched"):
        lits = sorted({str(x) for x in g.literal})
        if g.surface.nunique() < 2 or len(lits) < 2:
            continue
        if not any(conflict(a, b) for i, a in enumerate(lits) for b in lits[i + 1:]):
            continue
        out.append({"kind": "claim_id", "key": cid, "values": " vs ".join(lits),
                    "where": "; ".join(f"{r.surface}/{r.file}:{int(r.line)}={r.literal}"
                                       for r in g.itertuples()),
                    "detail": str(g.detail.iloc[0])[:100]})
    return out


KEY_DF = 25      # a phrase used more often than this frames nothing in particular


def _norm(t: str) -> str:
    return re.sub(r"[^a-z0-9.@+-]", "", t.lower())


# T64.2: the rare-token set can be pinned to a snapshot instead of recomputed.
# Set by t641_rare_df_sensitivity.py to measure whether pinning it actually
# stabilises the baseline across an edit; None means "recompute", the default.
_FROZEN_RARE = None


def _rare_from(sents) -> set:
    if _FROZEN_RARE is not None:
        return _FROZEN_RARE
    df_tok = Counter()
    for s in sents:
        if s["surface"] == "readme":
            continue
        df_tok.update(tokens(s["text"])[0])
    return {w for w, c in df_tok.items() if c <= RARE_DF}


def live_surfaces() -> dict:
    """surface -> {file name -> text}: what this script compares.

    t241's surfaces without the archived ones, plus any live letter. Every
    place below that used to call `t241.surfaces(None)` calls this instead."""
    out = {s: f for s, f in t241.surfaces(None).items()
           if s not in ARCHIVED_SURFACES}
    if LIVE_LETTERS:
        out[LIVE_LETTER_SURFACE] = {p.name: p.read_text(encoding="utf-8")
                                    for p in LIVE_LETTERS}
    return out


def rare_tokens() -> set:
    """The rare-token set of the tree as it stands. Used to take a snapshot."""
    out = []
    for surface, files in live_surfaces().items():
        for name, txt in files.items():
            out += sentences(surface, name, txt)
    return _rare_from(out)


def by_anchor(sents):
    """Detector 2: the same phrase on two surfaces, a different number in it.

    The key is the two tokens immediately before the literal, or the two
    immediately after -- "adds at most X", "X of 36". That is deliberately
    narrow. A window of eight tokens, or the whole sentence, fires on every pair
    that merely discusses the same quantity for different ontologies, and 455
    reports is the same as none. What actually drifts between the paper and the
    letter is a phrase copied with one number left behind, and a phrase is what
    this keys on. Phrases used more than KEY_DF times frame nothing in
    particular and are dropped.
    """
    rare = _rare_from(sents)

    slots = []
    for si, s in enumerate(sents):
        # token spans, not `len(prefix.split())`: `$+0.013$` sits inside one
        # token but the prefix "... at most $" splits into three, so counting
        # the prefix puts the index one past the number and `pre` picks up the
        # number itself. That is how the +0.020 injection went unreported the
        # first time this was run.
        toks, spans, pos = [], [], 0
        for t in s["text"].split():
            k = s["text"].index(t, pos)
            toks.append(t)
            spans.append((k, k + len(t)))
            pos = k + len(t)
        for m in t241.NUM.finditer(s["text"]):
            i = next((k for k, (a, b) in enumerate(spans)
                      if a <= m.start() < b), None)
            if i is None:
                continue
            pre = tuple(_norm(t) for t in toks[max(0, i - 2):i])
            post = tuple(_norm(t) for t in toks[i + 1:i + 3])
            keys = []
            if len(pre) == 2 and all(pre):
                keys.append(("pre",) + pre)
            if len(post) == 2 and all(post):
                keys.append(("post",) + post)
            win = " ".join(toks[max(0, i - 8):i + 9])
            slots.append({"si": si, "lit": m.group(1), "keys": keys,
                          "ctx": (tokens(win)[0] & rare) - {m.group(1)},
                          "win": " ".join(toks[max(0, i - 6):i + 7])})
    # Document frequency is computed over the DELIVERABLES only. README is a
    # surface to be checked, not one that gets a vote on which phrases are rare:
    # if it did, the same finding would key differently depending on whether the
    # README happens to be present -- and it is absent from the review package
    # by the exclusion rules, so the baseline would not survive the trip.
    df = Counter(k for sl in slots
                 if sents[sl["si"]]["surface"] != "readme"
                 for k in sl["keys"])
    inv = defaultdict(list)
    for i, sl in enumerate(slots):
        for k in sl["keys"]:
            if df[k] <= KEY_DF:
                inv[k].append(i)

    out, seen = [], set()
    for k, idx in inv.items():
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                si, sj = slots[i]["si"], slots[j]["si"]
                if sents[si]["surface"] == sents[sj]["surface"] or (i, j) in seen:
                    continue
                if not conflict(slots[i]["lit"], slots[j]["lit"]):
                    continue
                # the phrase aligns the two slots; a shared rare token in the
                # wider clause says they are about the same thing. "at most"
                # aligns a curvature bound with a ladder bound otherwise.
                topic = slots[i]["ctx"] & slots[j]["ctx"]
                if not topic:
                    continue
                seen.add((i, j))
                out.append({
                    "kind": "anchor", "key": " ".join(k) + " | " + ", ".join(sorted(topic)[:4]),
                    "values": f"{slots[i]['lit']} vs {slots[j]['lit']}",
                    "where": f"{sents[si]['surface']}/{sents[si]['file']} vs "
                             f"{sents[sj]['surface']}/{sents[sj]['file']}",
                    "detail": slots[i]["win"] + "  ||  " + slots[j]["win"]})
    return out


# T63b -- the handover README is a fourth surface, and until now the only one
# with no same-quantity check on it at all: t241 audits the deliverables, t601
# compared the three deliverables to each other, and nothing looked at the file
# a new session actually reads first. The incoming Chat session found five
# same-quantity-two-values pairs in it by hand on its first read. Adding it here
# costs one line and closes the gap that produced them.
#   Cross-surface only, not within README itself: a within-file pass reports 23
# findings that are almost all a table row's own three ontology values compared
# against each other, or two halves of a release date. The one real case it
# found -- 0.078->0.365 sitting beside 0.078->0.364 in the same file -- is
# caught anyway, because the stale half also disagrees with the abstract.
README = ROOT / "reports" / "README.md"


def scan(surf: dict | None = None):
    """`surf` defaults to the live surfaces as they are on disk. The self-test
    passes an in-memory copy with a fixture planted in it."""
    au = pd.read_csv(AUDIT, dtype={"literal": str})
    # t241 still writes the archived letter's rows into its audit.
    # They must not reach the claim_id detector.
    au = au[~au.surface.isin(ARCHIVED_SURFACES)]
    sents = []
    for surface, files in (live_surfaces() if surf is None else surf).items():
        for name, txt in files.items():
            sents += sentences(surface, name, txt)
    if README.exists():
        sents += sentences("readme", README.name,
                           README.read_text(encoding="utf-8"))
    return by_claim(au) + by_anchor(sents), len(sents)


BASE = None    # set in main(); reports/phase61/cross_surface_baseline.csv
DF_SNAP = "cross_surface_df.csv"


def token_df() -> dict:
    """Document frequency of every token, over the deliverables."""
    out = Counter()
    for surface, files in live_surfaces().items():
        for name, txt in files.items():
            for s in sentences(surface, name, txt):
                out.update(tokens(s["text"])[0])
    return dict(out)


def df_note(h, now: dict, was: dict) -> str:
    """T65.4 -- why a finding might be NEW without anything being wrong.

    A finding's key carries the rare tokens that confirmed the pairing, and rare
    is a document-frequency threshold. Edit the manuscript and a token can cross
    it, and the fingerprint changes, and an already-classified finding comes back
    as NEW. That is exactly what happened in Phase 63 when the README left the
    corpus, and it took a session to diagnose because the report gave no hint.

    T64.2 measured how easily it happens under random edits: not at all, at any
    perturbation size tried. But review comments are not random -- a reviewer who
    asks for a finding to be expanded adds sentences containing that finding's
    own topic tokens, which is the one distribution that moves these counts. So
    the diagnosis is printed rather than the possibility dismissed: one line, and
    a NEW that is really a key drift says so itself.
    """
    if not was:
        return ""
    toks = {t.strip() for t in h["key"].replace("|", " ").split() if t.strip()}
    moved = [(t, was.get(t, 0), now.get(t, 0)) for t in sorted(toks)
             if was.get(t, 0) != now.get(t, 0)]
    crossed = [m for m in moved if (m[1] <= RARE_DF) != (m[2] <= RARE_DF)]
    if crossed:
        return ("      🔴 key drift, not a new disagreement: "
                + ", ".join(f"{t} df {a}->{b} (crosses RARE_DF={RARE_DF})"
                            for t, a, b in crossed))
    if moved:
        return ("      key tokens moved but none crossed the threshold: "
                + ", ".join(f"{t} {a}->{b}" for t, a, b in moved[:4]))
    return "      key token frequencies unchanged since the baseline"


_WHERE_LINE = re.compile(r":\d+(?==)")


def fp_where(w) -> str:
    """Drop line numbers from `where` before it enters the fingerprint.

    Ruling 30. `where` is written `surface/file.tex:LINE=literal`, and LINE
    moves whenever a patch inserts a line above the finding -- which is what a
    patch does. The fingerprint changed with it, so an already-judged finding
    re-fired as NEW while its old row reported "no longer fires": one judgement
    counted twice, and the recorded reason lost. It fired that way in Phase 98,
    103 and 104, and each time cost a diagnosis loop.

    Three earlier rulings deferred this to after submission because it only ever
    produces false NEWs, never a miss. Ruling 30 reverses them: review9 ships
    cross_surface_baseline.csv as evidence, and changing the fingerprint after
    the package goes out means explaining to the internal reviewer why the next
    package's baseline does not match.

    The file and the literal stay in the fingerprint -- they are what makes two
    findings distinct. Only the line number goes.

    T601_OLD_FINGERPRINT=1 restores the pre-ruling-30 behaviour. It exists for
    t1051's control arm: a pole that passes proves nothing unless the same input
    fails without the fix, and this project has twice shipped a guard that was
    never shown to fire. Nothing else sets it.
    """
    if os.environ.get("T601_OLD_FINGERPRINT") == "1":
        return str(w)
    return _WHERE_LINE.sub("", str(w))


def fingerprint(h) -> str:
    return "|".join([str(h["kind"]), str(h["key"]), str(h["values"]),
                     fp_where(h["where"])])


def baseline_fps(b) -> list:
    """Recompute each baseline row's fingerprint from its own four columns.

    Deliberately NOT the stored `fingerprint` string: that column was written
    under the old, line-numbered scheme. Recomputing is what lets an existing
    baseline survive the change of scheme without every row firing once as new.
    """
    return [fingerprint(r) for r in b.to_dict("records")]


# The self-test's fixture. The two stale values this script
# was built on, as the sentence pairs they were: the main text said `12 of 36`
# and `at most +0.013`, the letter said `thirteen of thirty-six` and `+0.020`.
# They used to be injected into the letter itself. The letter is archived, and
# no pair of live sentences is guaranteed to survive R2, so both sides of each
# pair are planted -- which also means an R2 edit to the real sentences cannot
# turn this self-test red. `selftest` is not a word the paper uses; it is the
# rare token that tells the anchor detector the two sides are about the same
# thing, the part `36` and `oracle` played in the real cases. It sits within
# six tokens of each number so that it also lands in `detail`, which is how
# `selftest()` tells the planted pair from a real sentence that happens to
# share its phrase.
_FX_MAIN = ("\n\nT601 self-test fixture. The ladder is not separable from our "
            "selftest constants in $12$ of $36$ comparisons. In the ladder "
            "two-level selftest weighting adds at most $+0.013$ over that "
            "re-scaled gate.\n")
_FX_OTHER = ("\n\nT601 self-test fixture. The ladder is not separable from our "
             "selftest constants in {n} of thirty-six comparisons. In the ladder "
             "two-level selftest weighting adds at most {v} over that re-scaled "
             "gate.\n")


def selftest() -> bool:
    """Inject two values known to have been stale, confirm both are reported.

    The injection goes into an in-memory copy of the live
    surfaces -- the fixture above appended to one main-text file and one
    supplement file -- and `scan` is run on that copy. No file is opened for
    writing. Before this, the function rewrote the response letter twice and
    restored its bytes and (T78) its mtime, because t731 reads mtimes and one
    checker's self-test must not make a second checker lie. With nothing
    written there is nothing to restore, and that sentence holds by
    construction.

    A control arm runs first: the same fixture with nothing stale in it must
    produce NEITHER finding, or the two CAUGHT lines below would only show that
    the fixture collides with itself."""
    base = live_surfaces()
    if not base.get("main") or not base.get("sm"):
        print("[selftest] 🔴 no main-text or no supplement surface to plant the "
              "fixture in -- do not trust the check until this passes again.")
        return False
    fm, fs = sorted(base["main"])[0], sorted(base["sm"])[0]
    where = {f"main/{fm}", f"sm/{fs}"}

    def found(n: str, v: str) -> tuple[bool, bool]:
        surf = {k: dict(f) for k, f in base.items()}
        surf["main"][fm] += _FX_MAIN
        surf["sm"][fs] += _FX_OTHER.format(n=n, v=v)
        hits, _ = scan(surf)
        mine = [set(h["values"].split(" vs ")) for h in hits
                if h["kind"] == "anchor" and set(h["where"].split(" vs ")) == where
                and h["detail"].count("selftest") == 2]
        return {"12", "13"} in mine, {"+0.013", "+0.020"} in mine

    quiet = not any(found("twelve", "+0.013"))
    got13, got20 = found("thirteen", "+0.020")
    print(f"[selftest] control: same sentences, nothing stale -> "
          f"{'SILENT' if quiet else '🔴 FIRED'}")
    print(f"[selftest] injected `thirteen` -> {'CAUGHT' if got13 else '🔴 MISSED'}")
    print(f"[selftest] injected `+0.020`   -> {'CAUGHT' if got20 else '🔴 MISSED'}")
    return quiet and got13 and got20


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan-only", action="store_true",
                    help="skip the self-test (which, since Phase 123, writes "
                         "nothing)")
    ap.add_argument("--write-baseline", action="store_true",
                    help="freeze the current findings as the accepted set")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    base_p = OUT / "cross_surface_baseline.csv"

    ok = True
    if not args.scan_only:
        ok = selftest()
        if not ok:
            print("[t601] 🔴 self-test failed -- the scan below cannot be trusted")

    hits, n = scan()
    d = pd.DataFrame(hits, columns=["kind", "key", "values", "where", "detail"])
    d.to_csv(OUT / "cross_surface.csv", index=False)

    if args.write_baseline:
        # T93.2 (ruling 28) -- the baseline carries a `reason`. The fifth review
        # objected to long-lived baselines, and it was right about what it saw:
        # RRF and the test count were real problems that had been filed away.
        # A baseline entry is only legitimate when it records a judgement that
        # the finding is NOT a problem, and a bare row cannot tell that apart
        # from "we are not dealing with this yet". The reason is what separates
        # them, so it is carried across every refreeze rather than retyped.
        # The fingerprint is (kind, key, values, where), and all four drift: a
        # provenance rebuild renumbers the claim (P3699 -> P3814), and one more
        # literal joining the group rewrites `values` (-0.4 vs 0.4 -> -0.4 vs 0
        # vs 0.4). Either makes an already-judged entry re-fire as new while its
        # old row reports "no longer fires" -- one judgement, counted twice, and
        # the reason lost. So carry the reason by fingerprint first and by claim
        # key second. A claim_id renumber still drops it; the count of reasonless
        # rows printed below is what surfaces that.
        prev, by_key, n_had = {}, {}, 0
        if base_p.exists():
            _b = pd.read_csv(base_p, dtype=str).fillna("")
            if "reason" in _b.columns:
                _r = _b.reason.astype(str)
                prev = dict(zip(baseline_fps(_b), _r))
                by_key = {k: v for k, v in zip(_b.key.astype(str), _r) if v.strip()}
                n_had = int(_r.str.strip().ne("").sum())
        fps = [fingerprint(h) for h in hits]
        reasons, n_fp, n_key = [], 0, 0
        for f, h in zip(fps, hits):
            if prev.get(f, "").strip():
                reasons.append(prev[f]); n_fp += 1
            elif by_key.get(str(h["key"]), "").strip():
                reasons.append(by_key[str(h["key"])]); n_key += 1
            else:
                reasons.append("")
        d.assign(fingerprint=fps, reason=reasons).to_csv(base_p, index=False)
        snap = token_df()
        pd.DataFrame({"token": list(snap), "df": list(snap.values())}).to_csv(
            base_p.parent / DF_SNAP, index=False)
        blank = sum(1 for r in reasons if not r.strip())
        print(f"[base ] {len(d)} findings frozen into {base_p.name}; "
              f"{len(snap)} token frequencies into {DF_SNAP}")
        print(f"[base ] {blank} of {len(fps)} baseline entries carry no reason")
        # ruling 30 asks for this split by name: a refreeze that silently drops
        # judgements is the failure the two-level carry-over exists to prevent.
        print(f"[base ] reasons carried: {n_fp} by fingerprint, {n_key} by claim "
              f"key, {n_had - n_fp - n_key} of {n_had} lost")
        return 0

    known = set()
    if base_p.exists():
        b = pd.read_csv(base_p, dtype=str).fillna("")
        known = set(baseline_fps(b))
        if "reason" in b.columns:
            n_blank = int(b.reason.fillna("").astype(str).str.strip().eq("").sum())
            print(f"[base ] {len(b)} baseline entries, {n_blank} with no recorded "
                  f"reason -- a baseline row without one records only that nobody "
                  f"looked again")
    fresh = [h for h in hits if fingerprint(h) not in known]
    gone = len(known - {fingerprint(h) for h in hits})

    # "four surfaces" was typed here while there were four. Counted now, and
    # the surface that left is named, so a smaller sentence count is not read
    # as a smaller manuscript.
    names = list(live_surfaces()) + (["readme"] if README.exists() else [])
    print(f"[scan ] {n} sentences over {len(names)} surfaces ({', '.join(names)}); "
          f"{len(d)} findings, "
          f"{len(known)} in the baseline, **{len(fresh)} new**"
          + (f", {gone} baseline entries no longer fire" if gone else ""))
    print(f"[scan ] not compared, archived since Phase 123: "
          f"{', '.join(sorted(ARCHIVED_SURFACES))} ({t241.LETTER.name})")
    was = {}
    snap_p = base_p.parent / DF_SNAP
    if fresh and snap_p.exists():
        sn = pd.read_csv(snap_p)
        was = dict(zip(sn.token.astype(str), sn.df.astype(int)))
    now = token_df() if fresh else {}
    for h in fresh:
        print(f"  🔴 NEW [{h['kind']}] {h['key']}: {h['values']}")
        print(f"      {h['where']}")
        print(f"      {h['detail'][:170]}")
        note = df_note(h, now, was)
        if note:
            print(note)
    if not fresh:
        print("       nothing new. The baseline entries are classified in "
              "reports/phase60/cross_surface.md -- do not re-read them here.")
    print(f"[write] {OUT / 'cross_surface.csv'}")
    return 0 if (ok and not fresh) else 1


if __name__ == "__main__":
    sys.exit(main())
