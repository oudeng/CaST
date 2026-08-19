"""Single source of truth for the system's public name (decision D9-final).

The system is now **CaST** (Calibrated Structure-Text). It was called HyEm in
the R0 submission, when the design was presented as a hyperbolic-embedding
method, and briefly QuAM (Query-Adaptive Mixing) during Phase 2.5.

Phase 2 established verdict G0: an equal-capacity Euclidean twin is
statistically indistinguishable from the hyperbolic model at 5k and
significantly better at full scale, and the geometry effect never exceeds
|0.031| against capacity's 0.10 -> 0.42. A name asserting hyperbolic embedding
would therefore misdescribe the method.

Phase 2.5/2.6 then narrowed it further. The gain does not come from adapting
the weight per query: R0's gate sits at alpha ~ 0.89, the val optimum is
alpha* ~ 0.4, and simply recalibrating the weight recovers essentially the
whole gain (T2.6.3: `gate_recalibrated` ~ `alpha_const` on all six cells).
Query-adaptive routing adds a further +0.020 on GO only. So the load-bearing
mechanism is the *calibrated* combination of a structural and a textual
ranker, which is what CaST names.

What this module renames, and what it deliberately does not
-----------------------------------------------------------
Renamed: everything a reader sees -- papers, figures, reports, READMEs, and
the display strings emitted by new code. Import `SYSTEM_NAME` rather than
hard-coding, so the final name is one edit away.

NOT renamed, on purpose:

  * the Python package `hyem` and its module paths
  * on-disk artifact names: `u_hyem.npy`, `index_hyem.bin`, `adapter_hyem.pt`
  * method identifiers in result files: `hyem_soft`, `hyem_hard`,
    `hyem_no_gate`

These are load-bearing links, not branding:

  1. `code_HyEm/data/processed/` is the FROZEN R0 archive (md5-verified after
     every step). It physically contains `u_hyem.npy`, `adapter_hyem.pt` and
     `index_hyem.bin`. Renaming what the code looks for would make the frozen
     archive unreadable and destroy R0 reproducibility -- a hard requirement.
  2. 67 result CSVs under `reports/` carry `hyem_soft` / `hyem_no_gate` as
     values in their `method` column, and 1,180 artifact files on disk use the
     `*_hyem.*` names. Renaming the identifiers would orphan all of them or
     force a full re-run for no scientific gain.
  3. An identifier that appears in both a frozen archive and a published
     replication package is data, not a label. Changing it would be a
     compatibility break dressed up as a rename.

Use `display_method()` when a method identifier must be shown to a reader.
"""
from __future__ import annotations

# Decision D9-final. Change here and nowhere else.
SYSTEM_NAME = "CaST"
SYSTEM_NAME_LONG = "Calibrated Structure-Text"
LEGACY_SYSTEM_NAME = "HyEm"
INTERIM_SYSTEM_NAME = "QuAM"      # used in Phase 2.5 reports only, never published

# Internal identifier -> reader-facing label. Keys must keep the legacy prefix;
# see the module docstring for why.
METHOD_DISPLAY = {
    # R0 artifacts (the `hyem_*` keys are frozen on disk -- see above)
    "hyem_soft": f"{SYSTEM_NAME} (gate working point)",
    "hyem_hard": f"{SYSTEM_NAME} (hard routing)",
    "hyem_no_gate": "Structure branch only",
    # R1 ablation ladder (T2.6.3)
    "gate": f"{SYSTEM_NAME} (gate working point)",
    "gate_recalibrated": f"{SYSTEM_NAME} (gate, recalibrated)",
    "alpha_const": f"{SYSTEM_NAME} (constant weight)",
    "feasible_two_level": f"{SYSTEM_NAME} (query-adaptive)",
    "oracle_two_level": f"{SYSTEM_NAME} (oracle stratum, ceiling)",
    "quam_no_gate": "Structure branch only",
    # baselines and controls
    "euclid_text": "Dense text index",
    "bm25": "BM25",
    "bm25_dense_const": "BM25 + dense (calibrated)",
    "triple_const": f"{SYSTEM_NAME}-3 (dense + BM25 + structure)",
    "euclid_kg": "TransE-style KG embedding",
    "euclid_twin": "Euclidean twin (equal capacity)",
    "hyp_noR": "Hyperbolic, no radius constraint",
    "rwalk": "Random walk (DeepWalk-style)",
}


def display_method(method_id: str) -> str:
    """Reader-facing label for an internal method identifier."""
    return METHOD_DISPLAY.get(method_id, method_id)


def display_name(long: bool = False) -> str:
    return f"{SYSTEM_NAME} ({SYSTEM_NAME_LONG})" if long else SYSTEM_NAME
