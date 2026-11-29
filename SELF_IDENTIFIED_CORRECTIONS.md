# Self-identified corrections: the full record

Companion to the response letters of *CaST: Calibrated Structure–Text Retrieval for
Biomedical Ontologies* (manuscript JBHI-00881-2026).

## Second revision

The response to the reviewers of the second revision lists nine corrections that we
identified ourselves, MS-1 to MS-9. They are reproduced here as the letter gives them.

| # | What was wrong | What it affected | How it is resolved here |
|---|---|---|---|
| MS-1 | The previous revision did not say which of two structural embeddings produced the reported numbers, and where it implied an answer, the answer was wrong. The embedding exists in two equal-capacity versions, Lorentz and Euclidean. The configuration file names the Euclidean one, which is the one we recommend, and our previous response (R1-9) said that the recommended configuration "no longer uses hyperbolic arithmetic at all". Both statements are true of the recommended configuration. The runs behind the reported parent-retrieval numbers used the Lorentz embedding. | No reported number. Three descriptions: of the final system; of the geometry control, which covered the structural branch alone and the superseded two-signal system but not the final system; and of the temporal comparison, whose temporal runs used the Euclidean embedding while the random hold-out beside them used the Lorentz one. | Stated where each result is introduced: Sec. V-A, VI-H and VI-I; SM S2, S7-B, S7-D, S7-E and S9-B; the captions of Tables S1 and S28. New SM Sec. S7-C and Table S29 re-score the final system with the Euclidean embedding and the published weights unchanged. Over the six cells of `full` and `inductive` the largest change in CaST is 0.003 and every interval contains zero; `edge_holdout` has no Euclidean twin. Below the final system the effect is small but not uniform, and S7-C gives it in full. For the temporal comparison, Sec. VI-H keeps the published figures and adds the qualification, and SM S1-C gives, for each system that uses the structural signal, the largest change when one embedding is used on both sides. One summary sentence is weaker as a result: Sec. VII-B said that the margin over the three-signal system on new concepts "roughly doubles"; it now says that the margin grows on all three ontologies and about doubles on two. |
| MS-2 | In Table S16, the *frozen* column of the five-feature rows under `inductive` was computed with the weight vector (0.2, 0.3, 0.3, 0.1, 0.1), not with the published (0.1, 0.3, 0.4, 0.1, 0.1), and the caption did not say so. | The reading of that column. The transfer claim rests on the *LOO* column, which does not depend on the vector. | Stated in the caption. |
| MS-3 | SM S4-B cited "the last row" of a table for what the system loses without the dense channel (0.104, 0.247 and 0.137). No table in the supplement prints that arm. | A pointer. The numbers are correct. | The sentence now says that the arm is not tabulated and what it is: BM25 and structure alone, against the four-channel configuration that preceded the final system, under `inductive`. |
| MS-4 | In the same section, the three min–max differences under `full` were printed as +0.0006, +0.0002 and +0.0007. Table S17 gives +0.0003, +0.0004 and +0.0009. | Three numbers in the prose; the table was correct. The prose kept the values from before BM25's constants were re-selected in the previous round, when the table was regenerated. The conclusion drawn from them is unchanged. | Corrected to the tabulated values. |
| MS-5 | SM S1-A said that Table S9 reports the lexical strata under the hand-written stop list and under four thresholds, $\theta \in \{0.5, 1, 2, 5\}\%$. The table prints the hand-written list and one threshold, the adopted $\theta = 2\%$. | The description of a table. | Corrected. The other three thresholds were examined and are not printed, and the text now says so. |
| MS-6 | The caption of Fig. S1 said that the figure shows the ladder of Table S4. Table S4 is the ladder under `full`; the figure shows it under `inductive`, and it was drawn before the validation split was corrected. | A caption. | Corrected. The caption now points to Table S33 for the rung differences before and after that correction. |
| MS-7 | The Data and Code statement cited the deposit of the previous round. That deposit holds the Euclidean models, for two of the three protocols; it does not hold the Lorentz models behind the reported numbers. The statement and our previous response (R1-8) also listed a discriminator and prebuilt indexes among its contents. It contains neither: its index files are the arrays from which an index is built. | Whether the reported numbers can be regenerated from the deposited models. No reported number. | A new version of the deposit (DOI 10.5281/zenodo.24648267; repository tag `v1.1-jbhi-r2`) holds the Lorentz models behind the reported numbers under all three protocols, their Euclidean twins under `full` and `inductive`, and the models of the temporal runs, with the node text embeddings the indexes are built from. The Data and Code statement cites this version and lists what it holds. The release notes in the record list every difference from the previous version, including the faults in how that version was packaged and described. |
| MS-8 | Sec. VI-H and SM S1-C gave the fall of BM25 + dense on HPO, from the random hold-out to concepts that are new in time, as 0.228. The value in Table S1 is 0.226. | One number, printed twice in the prose. The earlier figure predated the re-selection of BM25's constants reported in the previous round. | Corrected to 0.226. |
| MS-9 | Three sentences of the main text (Sec. VI-B, VI-J and VII-C) said that min–max normalization and the logistic combiner are statistically indistinguishable from the published constants in 12 of 36 contrasts, and SM S4-B said "in most cells". Thirty-six is the number of contrasts over all four alternative rules, and twelve the count over all four. For the two rules those sentences name, the count is 9 of 18. | How often those two rules cannot be separated from ours. The earlier wording understated it: a third of the contrasts, where the figure is a half. | Corrected in all four places; the new Table VI uses the corrected count. The caption of Table S17, which gives 12 of 36 over all alternatives, was correct and is unchanged. |

## First revision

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

*The second-revision section is generated from the correction table of the
second-revision response letter, nine rows, and checked against it cell by cell. The
first-revision section is the text of this file in v1.0 of this repository, unchanged.*
