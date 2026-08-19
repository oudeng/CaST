#!/usr/bin/env python
"""Word count for the drafted sections, on the prose only.

Floats (figure/table environments and their captions) and \\input lines are
excluded, because the page budget accounts for them separately; the argument of
inline commands such as \\revised, \\emph and \\texttt is kept, because it is
prose the reader sees.
"""
from __future__ import annotations
import re, sys
from pathlib import Path

MAIN = Path("CAST_ROOT/paper_JBHI_R1/main/sections")
# Phase 9 structure and the 10-page ceiling of D22. Owner is who drafts the
# prose: Chat writes the framing sections, this repository writes the four that
# carry measurements.
BUDGET = {"00_abstract": 250, "01_intro": 900, "02_related": 800,
          "03_tasks": 450, "04_protocol": 800, "05_method": 850,
          "06_results": 900, "07_discussion": 900, "08_conclusion": 250,
          "09_backmatter": 150}
OWNER = {"00_abstract": "chat", "01_intro": "chat", "02_related": "chat",
         "03_tasks": "code", "04_protocol": "code", "05_method": "code",
         "06_results": "code", "07_discussion": "chat", "08_conclusion": "chat",
         "09_backmatter": "code"}


def prose(tex: str) -> str:
    tex = re.sub(r"(?m)(?<!\\)%.*$", "", tex)
    tex = re.sub(r"\\begin\{(figure\*?|table\*?)\}.*?\\end\{\1\}", "", tex, flags=re.S)
    tex = re.sub(r"(?m)^\\(input|label|bibliography\w*)\{[^}]*\}\s*$", "", tex)
    tex = re.sub(r"\\(revised)\[[^\]]*\]", "", tex)
    tex = re.sub(r"\\(begin|end)\{[^}]*\}", " ", tex)
    tex = re.sub(r"\\(cite|ref|eqref|cref)\{[^}]*\}", "X", tex)
    tex = re.sub(r"\$[^$]*\$", "X", tex)
    tex = re.sub(r"\\[a-zA-Z@]+\*?", " ", tex)      # remaining commands
    tex = re.sub(r"[{}~\\&_^]", " ", tex)
    tex = tex.replace("---", " ").replace("--", " ")
    return tex


def count(p: Path) -> int:
    return len([w for w in prose(p.read_text()).split() if re.search(r"[A-Za-z0-9]", w)])


if __name__ == "__main__":
    tot = 0
    by_owner = {"chat": 0, "code": 0}
    print(f"{'section':<16}{'owner':>6}{'words':>7}{'budget':>8}{'delta':>8}")
    for stem, b in BUDGET.items():
        p = MAIN / f"{stem}.tex"
        n = count(p) if p.exists() else 0
        tot += n
        by_owner[OWNER[stem]] += n
        flag = "" if n <= b else "  OVER"
        print(f"{stem:<16}{OWNER[stem]:>6}{n:>7}{b:>8}{n - b:>+8}{flag}")
    print(f"{'TOTAL':<16}{'':>6}{tot:>7}{sum(BUDGET.values()):>8}")
    print(f"{'  chat prose':<16}{'':>6}{by_owner['chat']:>7}")
    print(f"{'  code prose':<16}{'':>6}{by_owner['code']:>7}")
