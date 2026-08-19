#!/usr/bin/env python
"""Phase 3.7 T3.7.3 -- hunt for numbers attributed to the wrong structural family.

The 0.42 error was of a specific kind: a value belonging to the random-walk
family was written as if it described our margin-ranking branch. That kind of
mistake propagates silently, so this pass (a) re-locates every number in the
manuscript that could plausibly be a per-family retrieval value, and (b) checks
it against every family's actual value, reporting which family it matches.

Writes reports/phase3_7/crossfamily_check.md
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path("CAST_ROOT")
PAPER = ROOT / "paper_JBHI_R1"
OUT = ROOT / "reports" / "phase3_7" / "crossfamily_check.md"

FILES = sorted(list((PAPER / "main" / "sections").glob("*.tex"))
               + list((PAPER / "SM" / "sections").glob("*.tex")))

# Two value sets. A manuscript number is only suspicious if it can be found among
# the OTHER families' values and nowhere among ours. Levels and differences are
# kept apart: comparing a "+0.152" increment against a table of absolute levels
# produces pure coincidence, which is what the first version of this check did.
SEED = pd.read_csv(ROOT / "reports" / "phase2" / "fullscale_capacity_seedagg.csv")
RWK = pd.read_csv(ROOT / "reports" / "phase2_5" / "rwalk_go.csv")
CAP = pd.read_csv(ROOT / "reports" / "phase2" / "capacity_indexability.csv")

def family_values() -> pd.DataFrame:
    rows = []
    q = SEED[(SEED.method == "hyem_no_gate") & (SEED.metric == "QH_parent_hits10")]
    for _, r in q.iterrows():
        rows.append({"family": r.family, "value": round(float(r["mean"]), 3),
                     "where": f"{r.dataset}/{r.scale}/{r.protocol}/d{r.dim}/{r.layer}/{r.query_set}",
                     "source": "phase2/fullscale_capacity_seedagg.csv"})
    q = RWK[(RWK.metric == "hyem_no_gate/QH_parent_hits10") & (RWK.rule == "adaptive")]
    for _, r in q.iterrows():
        rows.append({"family": r.family, "value": round(float(r["mean"]), 3),
                     "where": f"go/{r.protocol}/d{r.dim}/{r.layer}/seed{r.seed}",
                     "source": "phase2_5/rwalk_go.csv"})
    for _, r in CAP.iterrows():
        for col, lay in (("QH_h10_inductive_ALL", "all"), ("QH_h10_inductive_Lzero", "L-zero")):
            rows.append({"family": f"margin_{'lorentz' if r.geometry=='lorentz' else 'euclid'}",
                         "value": round(float(r[col]), 3),
                         "where": f"{r.dataset}/full/inductive/d{r.dim}/{lay}",
                         "source": "phase2/capacity_indexability.csv"})
    return pd.DataFrame(rows)


def our_levels() -> set:
    """Every absolute Hits@10 level any CaST arm attains, at 3 decimals."""
    out = set()
    for f, cols in ((ROOT / "reports" / "phase2_6" / "ladder_perquery.csv",
                     ["euclid_text__hits10", "quam_no_gate__hits10", "gate__hits10",
                      "gate_recalibrated__hits10", "alpha_const__hits10",
                      "feasible_two_level__hits10", "oracle_two_level__hits10"]),
                    (ROOT / "reports" / "phase2_6" / "fusion_perquery.csv",
                     ["bm25", "bm25_dense_const", "alpha_const", "triple_const",
                      "euclid_text"])):
        d = pd.read_csv(f)
        d = d[d.answerable == 1]      # the evaluation set the paper reports on
        for c in cols:
            if c not in d.columns:
                continue
            g = d.groupby(["dataset", "protocol", "layer", "seed"])[c].mean()
            out |= {round(float(v), 3) for v in g.values}
            g2 = d.groupby(["dataset", "protocol", "layer"])[c].mean()
            out |= {round(float(v), 3) for v in g2.values}
    q = SEED[(SEED.method.isin(["hyem_no_gate", "hyem_soft"]))
             & (SEED.metric == "QH_parent_hits10")
             & (SEED.family.isin(["margin_lorentz", "margin_euclid"]))]
    out |= {round(float(v), 3) for v in q["mean"].values}
    for _, r in CAP.iterrows():
        out |= {round(float(r[c]), 3)
                for c in ("QH_h10_inductive_ALL", "QH_h10_inductive_Lzero")}
    return out


FAM = family_values()
OURS_LEVELS = our_levels()
OTHERS = {"rwalk", "transe_kg", "text_baseline"}
FAM = FAM[FAM.family.isin(OTHERS)]


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    L = ["# T3.7.3 · 跨族混用检查", "",
         "> 由 `code_HyEm/exp_basic/t37_crossfamily.py` 生成。",
         "> 动机：`0.42` 那处错误是把**随机游走族**的值写成了本文的 margin 结构分支。",
         "> 本检查把稿件中每一个形如 `0.xxx` 的检索数值，与**所有家族**的实测值比对，",
         "> 报告它能匹配上哪些家族——若只匹配 `rwalk` / `transe_kg` 而不匹配 margin，即为高危。", "",
         "| 文件:行 | 数值 | 唯一匹配的家族 | 判定 |", "|---|---|---|---|"]
    flagged = 0
    seen = set()
    for f in FILES:
        for i, line in enumerate(f.read_text().splitlines(), 1):
            if line.lstrip().startswith("%"):
                continue
            # levels only: a leading + or - marks a difference, and differences are
            # verified claim-by-claim in prose_verification.csv instead.
            for m in re.finditer(r"(?<![\d.+\-])0\.(\d{3})(?![\d])", line):
                v = round(float(m.group(0)), 3)
                if v < 0.02:                      # p-values, tolerances -- not retrieval scores
                    continue
                hit = FAM[FAM.value == v]
                if hit.empty:
                    continue
                key = (f.name, i, v)
                if key in seen:
                    continue
                seen.add(key)
                if v in OURS_LEVELS:
                    continue                       # our own arms attain it too: fine
                fams = set(hit.family)
                flagged += 1
                ex = hit.iloc[0]
                L.append(f"| `{f.name}:{i}` | {v:.3f} | {', '.join(sorted(fams))} | "
                         f"⚠️ 只匹配非本文家族 — {ex['where']} ({ex['source']}) |")
    if flagged == 0:
        L.append("| — | — | — | ✅ **无**：稿件中没有任何检索数值只能匹配 "
                 "`rwalk` / `transe_kg` / `text_baseline` 而匹配不上 margin 分支 |")
    L += ["", f"**命中 {flagged} 处。**", "",
          "### 方法与局限", "",
          "- 比对范围：`fullscale_capacity_seedagg.csv`（margin 双几何 / rwalk / transe / text，"
          "两个尺度 × 两个协议 × 四个 d × 四个分层 × 两个查询集）、`rwalk_go.csv`（GO 全部家族）、"
          "`capacity_indexability.csv`（Table S4）。",
          "- **只检查绝对水平值**（三位小数、且前面没有 `+`/`-`）。差值（`+0.152` 这类）不参加",
          "  自动比对——把差值与绝对值同表比较只会产生巧合，第一版检查正是如此，15 处命中全是碰撞。",
          "  差值由 `prose_verification.csv` 的 16 条逐条重算覆盖。",
          "- 放行条件放宽为「本文任一臂（含 CaST-2/-3、BM25 组合、门控各档）在任一格取到过该值」，",
          "  因此只有**本文所有臂都取不到、而别的家族取得到**的数值才会被标出。",
          "- **匹配到 margin 分支即放行**，因此本检查回答的是「这个数是不是只可能来自别的家族」，",
          "  不是「这个数在这句话里用得对不对」——后者由 `prose_verification.csv` 承担。"]
    OUT.write_text("\n".join(L) + "\n")
    print("\n".join(L[:24]))
    print(f"\n[write] {OUT}")


if __name__ == "__main__":
    main()
