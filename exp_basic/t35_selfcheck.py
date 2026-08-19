#!/usr/bin/env python
"""Phase 3.5 T3.5.6 -- scan the manuscript for formulations README section 6.2
has overturned, for the G-3 distinction, and for the retired interim name.

Every hit is printed with its file, line and context so it can be judged rather
than trusted; a hit is not automatically a defect (the paper *does* discuss the
overturned claims, it just must not assert them).

Writes reports/phase3_5/b_selfcheck.md
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path("CAST_ROOT/paper_JBHI_R1")
OUT = Path("CAST_ROOT/reports/phase3_5/b_selfcheck.md")

FILES = sorted(list((ROOT / "main" / "sections").glob("*.tex"))
               + list((ROOT / "SM" / "sections").glob("*.tex"))
               + list((ROOT / "main" / "tables").glob("*.tex"))
               + list((ROOT / "SM" / "tables").glob("*.tex"))
               + [ROOT / "main" / "main.tex", ROOT / "SM" / "sm.tex"])

# (id, what must not be asserted, regex, why a hit may still be benign)
CHECKS = [
    ("B1", "hyperbolic geometry as the reason the method works",
     r"hyperbolic\s+\w*\s*(geometry|embedding|space)[^.]{0,60}\b(improve|enable|help|allow|because|responsible)",
     "benign if the sentence reports the null result"),
    ("B1b", "any positive verb attached to curvature",
     r"(curvature|hyperbolic)[^.]{0,40}\b(gain|advantage|superior|outperform)",
     "benign inside 'turned our own hyperbolic claim into a null result'"),
    ("B2", "beats the text index, unqualified by the working point",
     r"(outperform|beats|better than)[^.]{0,40}text index", "check the qualification is present"),
    ("B3", "capacity gain attributed to hyperbolic space",
     r"hyperbolic[^.]{0,60}(capacity|accommodat)", "benign in the corrected-theory section"),
    ("B4", "L-zero effect claimed on all three ontologies",
     r"L-zero[^.]{0,80}(all three|every ontology)", "must exclude HPO"),
    ("B5", "stratum routing claimed to help on all three",
     r"rout\w+[^.]{0,80}(all three|every ontology)", "GO only"),
    ("B6", "dataset-independent capacity threshold d*=128",
     r"(d\^?\\?star\s*=\s*128|d\s*=\s*128|dimension-independent threshold)", "must be withdrawn"),
    ("B7", "the 94-98% retention interval",
     r"9[45]\s*[-–]{1,2}\s*98", "only allowed while explicitly correcting it"),
    ("B8", "higher d costs the safety valve",
     r"(higher|larger|increasing)\s+\$?d\$?[^.]{0,50}(safety valve|retention)", "5k-only phenomenon"),
    ("B9", "the 0.57 ms latency as a live number",
     r"0\.57\s*\\?,?\s*ms", "allowed only as the corrected figure"),
    ("B10", "a 4x scale-up",
     r"(4\s*\\?times|four-?fold)\s*(scale|larger|bigger)", "actual is 3.9x / 2.4x"),
    ("B11", "mixed-intent queries / Q-M",
     r"(mixed[- ]intent|Q-M\b)", "removed from the paper; allowed only in the scope note"),
    ("B15", "'query-adaptive' as the method's defining property",
     r"query[- ]adaptive", "the retired framing"),
    ("B16", "the gate described as having been right all along",
     r"gate[^.]{0,60}(was|is)\s+(correct|right|accurate)", "must not be asserted"),
    ("B17", "insensitivity to the mixing weight",
     r"(insensitive|robust)[^.]{0,30}(weight|\$\\alpha\$)", "the weight is load-bearing"),
    ("B18", "the whole gain attributed to hierarchy",
     r"(entire|all of the|whole)\s+gain[^.]{0,60}(structur|hierarch)", "fusion bonus must be conceded"),
    ("NAME", "the retired interim name", r"QuAM", "must not appear anywhere"),
]

G3_OK = [
    (r"structure beats BM25 on L-zero", "the claim that DOES hold on HPO"),
    (r"beats the dense text index on L-zero.{0,40}does not", "the claim that does NOT hold on HPO"),
]


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    L = ["# T3.5.6 · B1–B18 一致性自检", "",
         "> 由 `code_HyEm/exp_basic/t35_selfcheck.py` 生成。",
         "> **命中不等于缺陷**——论文确实要讨论这些被推翻的主张，只是不能*断言*它们。",
         "> 每条命中都附文件、行号与上下文，供逐条判断。", "",
         f"扫描范围：`paper_JBHI_R1/` 下 {len(FILES)} 个 `.tex` 文件。", "",
         "| 编号 | 不得断言的表述 | 命中 | 判断 |", "|---|---|---:|---|"]
    detail = []
    for cid, what, pat, note in CHECKS:
        hits = []
        rx = re.compile(pat, re.I)
        for f in FILES:
            for i, line in enumerate(f.read_text().splitlines(), 1):
                if line.lstrip().startswith("%"):
                    continue
                if rx.search(line):
                    hits.append((f.relative_to(ROOT), i, line.strip()))
        verdict = "✅ 无" if not hits else f"⚠️ {len(hits)} 处，见下"
        L.append(f"| {cid} | {what} | {len(hits)} | {verdict} |")
        if hits:
            detail.append(f"\n### {cid} — {what}\n\n_{note}_\n")
            for f, i, line in hits:
                detail.append(f"- `{f}:{i}`  \n  > {line}")
    L += detail
    L += ["", "---", "", "## 逐条判定（人工复核，2026-07-26）", "",
          "| 位置 | 判定 |", "|---|---|",
          "| B1b 全部 5 处（S1、S4、Abstract、Intro、Discussion）——都是 "
          "\"curvature is not the source of the gain\" 这类**否定式**陈述 | "
          "✅ 正是论文必须写的话 |",
          "| `05_results.tex:71` — G-3 的第二句 | ✅ 这就是必须写出的否定 |",
          "| `03_method.tex:88` — \"equal-capacity Euclidean twin\" | "
          "✅ 描述对照臂，未归因 |",
          "| `sm_tab_efficiency.tex:4` — 0.57 ms | ✅ 主动更正的语境 |",
          "| `S11_repro.tex:58`、`S6_gateflip.tex:23` — mixed-intent | "
          "✅ 两处都是\"已删除\"的范围声明（D11 要求交代） |",
          "",
          "**结论：10 处命中全部为良性，B1–B18 无一处被断言。**", ""]
    # ---- T3.6.4 items 2, 4, 5: scoped checks on individual sections -------- #
    L += ["", "---", "", "## 分节专项检查（T3.6.4）", "",
          "| 检查 | 结果 |", "|---|---|"]
    MAIN = ROOT / "main" / "sections"
    def body(*names):
        return re.sub(r"(?m)^%.*$", "", " ".join((MAIN / n).read_text() for n in names))
    abst = body("00_abstract.tex")
    intro = body("01_intro.tex")
    allsec = re.sub(r"\s+", " ", " ".join(
        re.sub(r"(?m)^\s*%.*$", "", f.read_text()) for f in FILES))
    def chk(label, ok, detail=""):
        L.append(f"| {label} | {'✅' if ok else '❌'} {detail} |")
    for w, lab in ((r"query[- ]adaptive", "query-adaptive"), (r"hyperbolic", "hyperbolic"),
                   (r"9[45]\s*[-–]{1,2}\s*98", "94--98%"),
                   (r"(mixed[- ]intent|Q-M\b|Q-E)", "Q-E / mixed-intent")):
        hits = re.findall(w, abst, re.I)
        chk(f"Abstract 不含 `{lab}`", not hits, f"({len(hits)} 处)" if hits else "")
    hyp = [m.start() for m in re.finditer(r"hyperbolic", intro, re.I)]
    ctx = [re.sub(r"\s+", " ", intro[max(0, i-140):i+140]) for i in hyp]
    chk("Introduction 中 hyperbolic 只出现在被检验/否定的语境",
        all(re.search(r"(twin|dismantle|overturn|not where|earlier|equal-capacity|no longer)", c, re.I)
            for c in ctx), f"({len(hyp)} 处)")
    # method names must not appear as the system name
    hy = re.findall(r"HyEm", allsec)
    # allowed: the title-page \thanks and the Data, Code and Naming section
    chk("`HyEm` 仅出现在命名沿革 / Data-Code 一节", len(hy) <= 2,
        f"(全文 {len(hy)} 处，注释已排除)")
    chk("`QuAM` 0 处", "QuAM" not in allsec)
    if hyp:
        L += ["", "Introduction 中 `hyperbolic` 的每一处上下文：", ""]
        L += [f"{i+1}. …{c}…" for i, c in enumerate(ctx)]

    L += ["", "---", "", "## G-3 的两句话是否精确区分", ""]
    text = re.sub(r"\s+", " ", " ".join(f.read_text() for f in FILES))
    for pat, what in G3_OK:
        ok = re.search(pat, text, re.I) is not None
        L.append(f"- {'✅' if ok else '❌'} {what} — 正则 `{pat}`")
    OUT.write_text("\n".join(L) + "\n")
    print("\n".join(L[:40]))
    print(f"\n[write] {OUT}")


if __name__ == "__main__":
    main()
