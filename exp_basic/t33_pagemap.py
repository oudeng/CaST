#!/usr/bin/env python
"""Phase 3 -- per-section page map, from the .aux of the built PDFs."""
from __future__ import annotations
import re, subprocess
from pathlib import Path

ROOT = Path("CAST_ROOT/paper_JBHI_R1")
OUT = ROOT / "pagemap.txt"
NAMES = {
    "sec:intro": "I. Introduction", "sec:related": "II. Related Work",
    "sec:method": "III. CaST (Method)", "sec:protocol": "IV. Evaluation Protocol",
    "sec:results": "V. Results", "sec:discussion": "VI. Discussion & Limitations",
    "sec:conclusion": "VII. Conclusion", "sec:data-code": "Data, Code and Naming",
    "tab:data": "Table I", "tab:ladder": "Table II", "tab:capacity": "Table III",
    "fig:arch": "Fig. 1", "fig:calib": "Fig. 2",
}


def labels(aux: Path):
    out = {}
    for m in re.finditer(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}\{(\d+)\}", aux.read_text()):
        out[m.group(1)] = (m.group(2), int(m.group(3)))
    return out


def pages(pdf: Path) -> int:
    r = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True)
    return int(re.search(r"Pages:\s+(\d+)", r.stdout).group(1))


def main():
    L = ["CaST R1 -- page map", "=" * 60, ""]
    aux = labels(ROOT / "main" / "main.aux")
    total = pages(ROOT / "main" / "main_clean.pdf")
    L.append(f"main_clean.pdf : {total} pages   (target 8.0, hard limit 8.5)")
    L.append(f"main_highlighted.pdf : {pages(ROOT / 'main' / 'main_highlighted.pdf')} pages")
    L.append(f"SM/sm.pdf : {pages(ROOT / 'SM' / 'sm.pdf')} pages (no limit)")
    L += ["", "starting page of each element (clean build):", "-" * 60]
    rows = [(NAMES[k], v[0], v[1]) for k, v in aux.items() if k in NAMES]
    for name, num, pg in sorted(rows, key=lambda r: (r[2], r[0])):
        L.append(f"  p.{pg:>2}  {num:>6}  {name}")
    # where the bibliography starts
    m = re.search(r"\\bibcite", (ROOT / "main" / "main.aux").read_text())
    import re as _re
    bbl = (ROOT / "main" / "main.bbl")
    ncite = len(_re.findall(r"\\bibitem", bbl.read_text())) if bbl.exists() else 0
    L += ["", "-" * 60,
          f"References typeset: {ncite}.",
          "",
          "Phase 3.7 spent the spare page in the prescribed order, recompiling after each",
          "step and stopping at 8 pages:",
          "",
          "   step                                                        pages",
          "   -----------------------------------------------------------------",
          "   after Phase 3.6 (five sections integrated, 36 refs)             7",
          "   step 1: restore components we actually use                      7",
          "           (Malkov2020 HNSW, Bordes2013 TransE, Lee2019+Gu2021     ",
          "            biomedical encoder; Johnson2021 NOT restored -- the    ",
          "            code contains no FAISS)                                ",
          "   step 2: restore JBHI-context references                         8   <-- STOP",
          "           (Li2023ERCIJBHI, Singhal2023, Zhou2025)                 ",
          "   step 3: Table III back into the main text                      not attempted",
          "   step 4: 150 more words of Related Work                         not attempted",
          "",
          "Steps 3 and 4 were not run: the instruction sets 8 pages as a hard stop and",
          "step 2 reached it. Table III therefore stays in the supplement (Table S4), with",
          "the R1-5 / R1-14 answers carried in the Results prose as arranged in Phase 3.5.",
          "",
          "Levers measured earlier and found INEFFECTIVE: cutting the bibliography from 52",
          "to 40 entries (0 pages, it ended mid-column); removing Fig. 1 (0 pages, float",
          "packing absorbs it); shortening Fig. 2 from 2.30 in to 2.05 in (0 pages)."]

    OUT.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
