"""Query stratification by lexical overlap and by hierarchy depth.

Motivation. Reviewer 3 objects that template-generated queries leak surface
form: for many Q-H queries the gold parent's label is literally a substring of
the source label ("Lens coloboma" -> "Coloboma"), so a lexical matcher answers
them without using hierarchy at all. Phase 0 measured this at 11.2% (HPO) and
43.8% (DO) of Q-H test queries, with a further 30.9% / 33.0% having *zero*
token overlap with every gold parent.

Splitting the test set on that axis separates the queries a text index can
solve by lexical overlap from the ones where hierarchical structure is the only
available signal. The same split is reused in Phase 2, hence a module rather
than an analysis script.

Layers (Q-H, on the source label vs the gold parent labels):
  L-sub   at least one gold parent's full label occurs as a substring of the
          source label, after case/whitespace normalization
  L-part  not L-sub, but shares >= 1 content token with some gold parent
  L-zero  token intersection with *every* gold parent is empty

Stopword rules (T2.25 / risk L-12)
----------------------------------
Which tokens count as "content" decides the split, so the stopword list *is*
the stratum definition. Two rules are available and both are first class:

  "default"   the historical hand-written `STOPWORDS`: generic function words
              plus `abnormal / abnormality / abnormalities`. Those three are
              HPO scaffolding, chosen by the authors after looking at HPO, and
              nothing analogous is removed for DO or GO. Everything produced
              before T2.25 uses this rule, so it remains the default and its
              behaviour is bit-identical to before.
  "adaptive"  generic function words plus every token occurring in more than
              `threshold` of *that ontology's own* node labels. The rule is
              stated once and applied identically to all ontologies; what it
              removes is decided by the ontology's vocabulary statistics, not
              by the authors. It removes GO's `regulation / process / activity
              / binding` and HPO's `abnormality / morphology / increased` by
              the same mechanism.
  "adaptive_legacy"
              `STOPWORDS` union the adaptive set; kept only so T2.24's numbers
              can be reproduced exactly.

Use `make_stopwords(rule, labels=..., threshold=...)` to build the set, then
pass it to `classify_lexical` / `stratify_queries` via `stopwords=`. Passing
nothing keeps the historical behaviour.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

LEXICAL_LAYERS = ["L-sub", "L-part", "L-zero"]
DEFAULT_DEPTH_BUCKETS = [(0, 3), (4, 6), (7, 9), (10, 10**6)]

# Generic English function words. Ontology-independent: no judgement about any
# particular vocabulary is encoded here, so the adaptive rule can keep them
# without reintroducing hand tuning.
FUNCTION_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "in",
    "is", "it", "its", "of", "on", "or", "that", "the", "to", "with", "within",
})

# HPO-specific scaffolding, added by hand in R0 because most HPO labels are
# prefixed with it. This is exactly the hand tuning risk L-12 is about: nothing
# equivalent was ever added for DO or GO.
HPO_SCAFFOLD_STOPWORDS = frozenset({"abnormal", "abnormality", "abnormalities"})

# The historical list. Mutable and module level because analysis scripts
# monkey-patch it; do not turn it into a frozenset.
STOPWORDS = set(FUNCTION_WORDS) | set(HPO_SCAFFOLD_STOPWORDS)

DEFAULT_ADAPTIVE_THRESHOLD = 0.02
STOPWORD_RULES = ("default", "adaptive", "adaptive_legacy")

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize(s: str) -> str:
    """Lowercase and collapse whitespace, for substring containment."""
    return re.sub(r"\s+", " ", s.strip().lower())


def _resolve_stopwords(stopwords: Optional[Iterable[str]]) -> Set[str]:
    """`None` means "whatever the module-level list currently is"."""
    return STOPWORDS if stopwords is None else set(stopwords)


def tokens(
    s: str,
    drop_stopwords: bool = True,
    stopwords: Optional[Iterable[str]] = None,
) -> Set[str]:
    ts = set(_TOKEN_RE.findall(s.lower()))
    return ts - _resolve_stopwords(stopwords) if drop_stopwords else ts


def label_document_frequency(labels: Iterable[str]) -> Tuple[Counter, int]:
    """Per-token document frequency over a set of labels.

    Returns (counter, n_labels). A token counts once per label however many
    times it occurs in it, so the frequency is a share of labels.
    """
    df: Counter = Counter()
    n = 0
    for lab in labels:
        if not lab:
            continue
        n += 1
        df.update(set(_TOKEN_RE.findall(lab.lower())))
    return df, n


def adaptive_stopwords(
    labels: Iterable[str],
    threshold: float = DEFAULT_ADAPTIVE_THRESHOLD,
) -> Set[str]:
    """Tokens occurring in more than `threshold` of the given labels.

    The ontology-adaptive part of the "adaptive" rule. `labels` should be all
    node labels of the ontology being stratified (not just the queried ones),
    so the statistic describes the ontology rather than the test split.
    """
    df, n = label_document_frequency(labels)
    if n == 0:
        return set()
    return {t for t, c in df.items() if c / n > threshold}


def make_stopwords(
    rule: str = "default",
    labels: Optional[Iterable[str]] = None,
    threshold: float = DEFAULT_ADAPTIVE_THRESHOLD,
) -> Set[str]:
    """Build the stopword set for one stratification rule.

    rule="default"          -> the historical hand-written list (labels unused)
    rule="adaptive"         -> FUNCTION_WORDS | adaptive_stopwords(labels, thr)
    rule="adaptive_legacy"  -> STOPWORDS      | adaptive_stopwords(labels, thr)
    """
    if rule == "default":
        return set(STOPWORDS)
    if rule not in ("adaptive", "adaptive_legacy"):
        raise ValueError(f"unknown stopword rule {rule!r}; expected one of {STOPWORD_RULES}")
    if labels is None:
        raise ValueError(f"rule={rule!r} needs the ontology's labels")
    base = set(FUNCTION_WORDS) if rule == "adaptive" else set(STOPWORDS)
    return base | adaptive_stopwords(labels, threshold)


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 0.0
    u = a | b
    return len(a & b) / len(u) if u else 0.0


@dataclass
class LexicalStratum:
    qid: str
    layer: str
    source_label: str
    gold_labels: List[str]
    max_jaccard: float
    substring_hit: bool
    n_gold: int


def classify_lexical(
    source_label: str,
    gold_labels: Sequence[str],
    stopwords: Optional[Iterable[str]] = None,
) -> LexicalStratum:
    """Assign one Q-H query to L-sub / L-part / L-zero.

    `stopwords=None` uses the module-level `STOPWORDS` (historical behaviour);
    pass the output of `make_stopwords(...)` to use another rule. L-sub is
    decided by substring containment and is therefore stopword-independent.
    """
    sw = _resolve_stopwords(stopwords)
    src_norm = normalize(source_label)
    src_tok = tokens(source_label, stopwords=sw)

    substring_hit = any(
        normalize(g) and normalize(g) in src_norm for g in gold_labels
    )
    jacs = [jaccard(src_tok, tokens(g, stopwords=sw)) for g in gold_labels]
    max_j = max(jacs) if jacs else 0.0
    shares_token = any(src_tok & tokens(g, stopwords=sw) for g in gold_labels)

    if substring_hit:
        layer = "L-sub"
    elif shares_token:
        layer = "L-part"
    else:
        layer = "L-zero"

    return LexicalStratum(
        qid="", layer=layer, source_label=source_label,
        gold_labels=list(gold_labels), max_jaccard=max_j,
        substring_hit=substring_hit, n_gold=len(gold_labels),
    )


def load_run(root: Path) -> Dict[str, object]:
    """Load the artifacts needed for stratification from one run directory."""
    root = Path(root)
    nodes = [json.loads(l) for l in open(root / "nodes.jsonl", encoding="utf-8")]
    id2name = {n["id"]: n.get("name", "") for n in nodes}
    depth = json.loads((root / "depth.json").read_text(encoding="utf-8"))
    parents = json.loads((root / "parents.json").read_text(encoding="utf-8"))
    return {"id2name": id2name, "depth": depth, "parents": parents, "nodes": nodes}


def source_label_of(q: dict, id2name: Dict[str, str]) -> str:
    """Label of the node a query is about.

    Prefers the canonical name of focus_id. Q-E has no focus_id and its text is
    a verbatim label/synonym copy, so the text itself is the label.
    """
    fid = q.get("focus_id")
    if fid and fid in id2name:
        return id2name[fid]
    if q["type"] == "QE":
        return q.get("text", "")
    pos = q.get("pos_ids") or []
    return id2name.get(pos[0], "") if pos else ""


def stratify_queries(
    queries: Iterable[dict],
    id2name: Dict[str, str],
    query_type: str = "QH",
    stopwords: Optional[Iterable[str]] = None,
) -> Dict[str, LexicalStratum]:
    """Lexical stratum for every query of the given type, keyed by qid.

    For Q-H the gold set is the direct parents (all of them; multi-parent
    queries are not truncated), so a query counts as L-zero only when it shares
    no content token with *any* gold parent.
    """
    sw = _resolve_stopwords(stopwords)
    out: Dict[str, LexicalStratum] = {}
    for q in queries:
        if q.get("type") != query_type:
            continue
        src = source_label_of(q, id2name)
        gold = [id2name.get(g, "") for g in (q.get("pos_ids") or [])]
        gold = [g for g in gold if g]
        if not src or not gold:
            continue
        st = classify_lexical(src, gold, stopwords=sw)
        st.qid = q["qid"]
        out[q["qid"]] = st
    return out


def depth_bucket(
    d: Optional[int],
    buckets: Sequence[Tuple[int, int]] = DEFAULT_DEPTH_BUCKETS,
) -> Optional[str]:
    if d is None:
        return None
    for lo, hi in buckets:
        if lo <= d <= hi:
            return f"{lo}-{hi}" if hi < 10**6 else f">={lo}"
    return None


def stratify_depth(
    queries: Iterable[dict],
    depth: Dict[str, int],
    buckets: Sequence[Tuple[int, int]] = DEFAULT_DEPTH_BUCKETS,
    query_type: Optional[str] = None,
) -> Dict[str, str]:
    """Depth bucket of each query's source node, keyed by qid.

    Depth comes from depth.json, which `compute_min_depths` fills with the
    *shortest* path to a root. On a DAG that understates depth for
    multi-parent nodes; it is kept for consistency with R0's depth.json.
    """
    out: Dict[str, str] = {}
    for q in queries:
        if query_type and q.get("type") != query_type:
            continue
        fid = q.get("focus_id") or (q.get("pos_ids") or [None])[0]
        if fid is None or fid not in depth:
            continue
        b = depth_bucket(int(depth[fid]), buckets)
        if b:
            out[q["qid"]] = b
    return out


def merge_small_buckets(
    assignment: Dict[str, str],
    min_n: int = 50,
    order: Optional[Sequence[str]] = None,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Merge buckets with fewer than `min_n` queries into their neighbour.

    Returns the new assignment and a map of old bucket -> merged bucket, so the
    report can state exactly which buckets were combined and why.
    """
    from collections import Counter

    counts = Counter(assignment.values())
    names = list(order) if order else sorted(counts, key=lambda b: _bucket_sort_key(b))
    remap: Dict[str, str] = {b: b for b in names}

    for i in range(len(names) - 1, 0, -1):
        b = names[i]
        cur = remap[b]
        if counts[cur] < min_n:
            prev = remap[names[i - 1]]
            merged = f"{prev}+{cur}" if "+" not in cur else f"{prev}+{cur.split('+', 1)[1]}"
            counts[merged] = counts.get(prev, 0) + counts[cur]
            counts.pop(cur, None)
            counts.pop(prev, None)
            for k in list(remap):
                if remap[k] in (prev, cur):
                    remap[k] = merged

    return {q: remap[b] for q, b in assignment.items()}, remap


def _bucket_sort_key(b: str) -> int:
    m = re.match(r">?=?(\d+)", b)
    return int(m.group(1)) if m else 0
