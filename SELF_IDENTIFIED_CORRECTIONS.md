# Self-identified corrections: the full record

Companion to the response letter of *CaST: Calibrated Structure–Text Retrieval for
Biomedical Ontologies* (JBHI-00881-2026, R1).

In preparing the revision we re-derived every number against the released artifacts and
re-checked our own theoretical claims against the measurements they were meant to predict.
That surfaced errors no reviewer raised.

The response letter tabulates the ones that **affect a claim made in the present version**.
The 7 below do not: they concern how the original submission was worded or
reported, and correcting them changes no number and no conclusion in this revision. They
are recorded here in full so that the record is complete — **nothing has been shortened,
only moved.**

---

1. The 5k subsets used in the original submission contain no concept deeper than
level 6, i.e. none of the 56% of HPO concepts that lie deeper. Conclusions about
scale in the original submission were not supported; all results here use the full
ontologies.

2. The radius penalty is a soft term with weight 0.1 and never enforces the budget: at
R = 0.5 and d = 256 the maximum norm is still above 2.0 and every point violates the
constraint. No setting of R makes the assumption of the distortion bound hold by
construction.

3. The radius sweep reported in the original submission had no resolution. It was run at
d = 32, where the maximum learned norm is 1.29-1.69, while the swept grid began at 2;
the penalty and its gradient were therefore identically zero at every grid point,
which is why the five outputs are byte-identical. We note this was a design fault in
the experiment, not an irregularity in the data.
Affecting reported numbers.

4. Table IV had its second to fourth column headers transposed.

5. Table V reported index size and latency from the 384d configuration, and its
"query latency" excluded text encoding entirely; the true end-to-end figure is
roughly 15 ms, of which the geometry-dependent part is 0.2-0.4% (Sec. V-D, SM S9-B).

6. The "4x scale-up" was 3.9x for HPO and 2.4x for DO.

7. The abstract's "94-98% of entity-centric baseline performance" held only for the 5k
subsets at d = 32. At full scale the corresponding retention is 98.6-99.9% of MRR;
the original figure understated it. Our earlier reading that a higher d aggravates
this cost holds only on the 5k subset; at full scale the largest loss is 0.6 pp and
none of it survives Holm correction.
Affecting the description of the method.

---

*Generated from the response letter, 7 items. If the letter's list changes, this
file must be regenerated with it.*
