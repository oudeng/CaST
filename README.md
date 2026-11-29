# CaST — Calibrated Structure–Text Retrieval for Biomedical Ontologies

Code and result files accompanying *CaST: Calibrated Structure–Text Retrieval for
Biomedical Ontologies* (manuscript JBHI-00881-2026, submitted to the IEEE Journal of
Biomedical and Health Informatics).

Grounding biomedical text in ontologies is normally evaluated as retrieval: given a
concept, return its parents. We show that this is two tasks. Within the inherited
weighting ladder, fusion-scale calibration rather than representation geometry
determines performance. A routing classifier's posterior is not a fusion weight.
These four sentences are quoted from the manuscript's abstract. The released
configuration, `FINAL_CONFIG.json`, combines five score features of four signal types
(a dense text index, BM25 over the same concept text, a structural embedding and two
traversal features), with one weight vector per protocol.

> ⚠️ The package is released for replication. Main-text Tables I–VI and Fig. 2 are
> generated from the files in `results/` by `exp_basic/regen_main_floats.py`; Section 3.1
> says what that command covers and what it does not.

---

## 1. Installation

```bash
git clone https://github.com/oudeng/CaST.git
cd CaST
conda create -n cast python=3.10 && conda activate cast
pip install -e .
```

Tested with Python 3.10.19, PyTorch 2.9.1+cu128, hnswlib 0.8.0 and
sentence-transformers 5.2.0.

`pyproject.toml` gives lower bounds only, so `pip install -e .` installs the versions
that are current when it runs. In a new environment built with the last two commands
above in November 2026, conda installed Python 3.10.22, and `pip install -e .`
installed PyTorch 2.14.1, Matplotlib 3.10.9 and sentence-transformers 6.3.0 and
compiled `hnswlib` 0.8.0 from source, which needs a C++ compiler. The command of
Section 3.1 passed there; Section 3.1 says what that means for the two figure files.

> **Note on `pip install -e .`** — an earlier release of this code declared the
> version `0.2.x`, which is not a valid PEP 440 version, and `pip install -e .` stops
> on it with a configuration error. The version is now `0.3.0`.

## 2. Data

Three public ontologies, each pinned to one release:

| Ontology | Release | Concepts |
|---|---|---:|
| HPO | `hp/releases/2026-01-08` | 19,408 |
| DO | `releases/2025-12-23` | 12,001 |
| GO | `releases/2026-06-15` | 38,245 |

`scripts/00_download_data.py` records the release and the MD5 of each file and rejects
a file whose MD5 does not match. By default it copies the
release files from a local directory (`--pinned_dir`); `--from_network` downloads from
the OBO PURLs instead, which serve the current release, so the check fails once a newer
release is out. The release files are not part of this package.

The text encoder is `pritamdeka/S-BioBERT-snli-multinli-stsb`, loaded through
`sentence-transformers` (`src/hyem/text/embedder.py`); `exp_basic/run_pipeline_R1.sh`
passes this name by default.

## 3. Reproducing the paper

### 3.1 Main-text Tables I–VI and Fig. 2, from the released result files

No training required:

    python exp_basic/regen_main_floats.py        # Tables I–VI and Fig. 2 -> regen_out/

The script first checks 51 files against the size and SHA-256 recorded in
`results/regen_inputs.tsv`: every data file under `results/`, and `FINAL_CONFIG.json`.
Thirty of the 51 are the inputs of the two generators; the map marks the other 21 with
`-`. If one of the 30 is missing, or differs and `--allow-changed-inputs` is not given,
the script stops before running a generator; a missing or changed file among the other
21 is reported as a warning and the run goes on.

It then copies the two generators, unedited, into a scratch copy of the directory
layout they were written for (`regen_out/_view/`) and runs them there:
`exp_basic/t91_main_floats.py` for the tables and `exp_basic/t92_main_figs.py` for the
figure. Fifteen of the files they write are compared with
`results/regen_expected.sha256`: the six `.tex` tables, seven CSVs (the source rows of
Tables I–V and the values plotted in the two panels of Fig. 2), and the two figure
files. The tables and the CSVs must match exactly. The two figure files matched the
recorded bytes under the Matplotlib they were recorded with (3.10.8, from the conda
defaults channel) and differed under Matplotlib 3.10.6, 3.10.7 and 3.10.9; the script
reports that difference without failing. The cell list of Table VI is written to
`regen_out/main/cell_lists/` and is not compared.

The generators' file names do not follow the printed table numbers:

| printed | table file | source rows |
|---|---|---|
| Table I | `tab1_ontologies.tex` | `table1_ontologies.csv` |
| Table II | `tab4_weights.tex` | `table4_weights.csv` |
| Table III | `tab2_tasks.tex` | `table2_tasks.csv` |
| Table IV | `tab3_main.tex` | `table3_main.csv` |
| Table V | `tab5_realmention.tex` | `table5_realmention.csv` |
| Table VI | `tab6_summary.tex` | — |

Inside the checkout the command writes only under `regen_out/`, which git ignores.

The exit status is 0 when every exact comparison passes, 1 when a generator fails or
an exact comparison fails, and 2 when an input of the generators is missing or differs.
`--allow-changed-inputs` runs the generators on inputs that differ from the map, for
example CSVs you recomputed; the outputs are still compared.

The table generator imports `torch` and `hnswlib` through the package's library,
so the dependencies of Section 1 have to be installed before the command is run.

This command does not regenerate Fig. 1, whose drawing script is not part of this
package, or the tables of the supplement.

### 3.2 The other scripts

The other scripts under `exp_basic/` and `scripts/` are shipped as the record of how
the models were trained and how the result files were computed. Most of them read run
directories or paths of the directory layout they were developed in, which this
checkout does not contain, and this package does not claim that any of them runs from
it. The trained models behind the reported numbers are archived (Section 7).

## 4. Repository layout

```
src/hyem/          library: ontology parsing, embeddings, geometry, indexing,
                   candidate pooling, evaluation, statistics
scripts/           numbered pipeline stages 00–18
exp_basic/         experiment drivers, aggregation, table and figure generators
FINAL_CONFIG.json  the released configuration: features, weights per protocol, BM25 constants
results/           result files; results/regen_inputs.tsv lists each with its size and
                   SHA-256 and marks the 30 that Tables I–VI and Fig. 2 are generated from
results/run_meta/  per ontology: node, edge and depth counts and the parent map of one
                   training cell, read by the Table I generator
regen_out/         written by exp_basic/regen_main_floats.py; ignored by git
```

> **Why the package is called `hyem`.** The system was developed under an earlier
> name. The Python package and the file names inside the archived artifacts still use
> it, because those identifiers are load-bearing links between this code and the
> archived artifacts — renaming them would orphan the released results for no
> scientific gain. They are identifiers, not a claim about the method.

## 5. Reproduction pitfalls

1. **HNSW must be seeded *and* single-threaded.** `hnswlib` builds its graph with
   random choices and, by default, several threads, and a seed alone does not fix the
   order in which threads insert nodes; `src/hyem/indexing/hnsw.py` therefore builds
   every index with `random_seed=100` and `num_threads=1`.
2. **`PYTHONHASHSEED=0` must be exported before the interpreter starts.** Setting
   it from inside the process is too late to have any effect.
3. **Pin torch to one thread for any timing measurement.**
4. **Run directories must encode the subset size**, or two scales of the same
   ontology share one directory.

## 6. Hardware

The results reported in the paper were produced on one NVIDIA RTX A6000 (48 GiB) with
an Intel Core i9-13900K and 128 GiB of system memory, except where the manuscript's
Data and Code statement says otherwise. The command of Section 3.1 needs no GPU: it
passed with no GPU visible to the process.

## 7. Trained artifacts

This repository holds the code and the result CSVs. The trained artifacts are archived
separately, under a DOI:

> **https://doi.org/10.5281/zenodo.24648267**

The record holds five archives of trained artifacts (1,011 files, 3.39 GB (3.16 GiB)
compressed and 3.77 GB (3.51 GiB) extracted), a snapshot of this repository at the tag
`v1.1-jbhi-r2`, and the files that describe them.

| archive | what it holds | cells | files | compressed |
|---|---|---:|---:|---|
| `cast-models-lorentz-v1.1-jbhi-r2.tar.gz` | per cell: the structural embedding, two query adapters, two gates, the two training configurations, the index configuration, and `splits.json`, `parents.json`, `stats.json` | 45 | 495 | 1.08 GB (1.01 GiB) |
| `cast-models-euclidean-v1.1-jbhi-r2.tar.gz` | the same files for the Euclidean cells | 30 | 330 | 0.72 GB (0.67 GiB) |
| `cast-models-temporal-euclidean-v1.1-jbhi-r2.tar.gz` | the same files, except `stats.json`, for the runs of the temporal split | 15 | 150 | 0.38 GB (0.35 GiB) |
| `cast-indexes-lorentz-euclidean-v1.1-jbhi-r2.tar.gz` | node text embeddings and indexable-node lists, one copy shared by the Lorentz and the Euclidean cells | — | 30 | 0.99 GB (0.93 GiB) |
| `cast-indexes-temporal-euclidean-v1.1-jbhi-r2.tar.gz` | node text embeddings and indexable-node lists of the temporal runs | — | 6 | 0.21 GB (0.20 GiB) |

A cell is one run: one ontology (HPO, DO or GO), one protocol and one seed (0 to 4).

**Two structural embeddings are shipped.** The structural embedding was trained twice at
`d=256`, once with the Lorentz and once with the Euclidean distance. The two training
configurations of a Euclidean cell differ from those of the Lorentz cell with the same
ontology, protocol and seed in the `geometry` field and in nothing else. The
parent-retrieval results reported in the paper were computed with the Lorentz cells.
`FINAL_CONFIG.json` reads `"geometry": "euclidean"`: that field names the embedding we
recommend, not the one behind the reported numbers. The runs of the temporal split used
the Euclidean embedding.

**Protocols.** The Lorentz archive covers `full`, `edge_holdout` and `inductive`, 15 cells
each. The Euclidean archive covers `full` and `inductive`, 15 cells each; no Euclidean run
exists under `edge_holdout`. The temporal archive holds 15 runs, five seeds for each
ontology, on node sets of their own.

**The index archives hold arrays, not indexes.** They contain the text embedding of every
node (`emb_nodes.npy`) and, for the `inductive` cells and the temporal runs, the list of
nodes that may be indexed (`index_allowed_nodes.npy`). These are the arrays an index is
built from; no built index file is shipped. No archive contains a discriminator file.

`MANIFEST.tsv` gives, for every file, its SHA-256 and the geometry, subset seed and
training seed of the cells that use it; `SHA256SUMS` covers the five archives, the code
snapshot and `MANIFEST.tsv`. `README_ARTIFACTS.md` in the record gives the layout inside
the archives and the commands to verify and extract them. `RELEASE_NOTES.md` in the
record lists what was wrong in v1.0 of the record (`10.5281/zenodo.21737346`).

## 8. License and citation

Released under the MIT license (see `LICENSE`).

The paper is manuscript JBHI-00881-2026, submitted to the IEEE Journal of Biomedical
and Health Informatics. `CITATION.cff` gives it as the preferred citation and lists the
archived artifacts of Section 7 among its references.
