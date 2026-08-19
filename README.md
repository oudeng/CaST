# CaST — Calibrated Structure–Text Retrieval for Biomedical Ontologies

Replication package for *CaST: Calibrated Structure–Text Retrieval for Biomedical
Ontologies* (**under review**, IEEE Journal of Biomedical and Health Informatics).

CaST grounds free-text queries in a biomedical ontology by combining three
rankers over one shared candidate pool — a dense text index, BM25 over the same
concept text, and a structural embedding of the `is-a` graph — with **mixing
weights that are constants chosen once on a validation split**, one pair per
query family. The finding the paper is built on is that a routing classifier's
posterior is not a fusion weight: recalibrating that weight, with no change to
the gate, the encoder or the embedding, accounts for the entire improvement.

> ⚠️ The package is released for replication. Numbers in the paper come from the
> CSVs in `results/`, and every table and figure in the manuscript is generated
> from them by the scripts in `exp_basic/` — nothing is typed by hand.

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

> **Note on `pip install -e .`** — an earlier release of this code could not be
> installed: its version string was not PEP 440 compliant, so the editable
> install failed for everyone who tried it. The version is now `0.3.0` and the
> editable install works. If you took the code from the earlier repository and
> could not install it, this was why.

Set `CAST_ROOT` to the checkout if you run scripts from another directory:

```bash
export CAST_ROOT=$(pwd)
```

## 2. Data

Three public ontologies, pinned by release and verified by checksum at download
time. Nothing needs an account or a licence.

| Ontology | Release | Concepts | Source |
|---|---|---:|---|
| HPO | `hp/releases/2026-01-08` | 19,408 | https://hpo.jax.org/ |
| DO | `releases/2025-12-23` | 12,001 | https://disease-ontology.org/ |
| GO | `releases/2026-06-15` | 38,245 | http://geneontology.org/ |

```bash
python scripts/00_download_data.py        # downloads and verifies md5 + sha256
```

The text encoder is `pritamdeka/S-BioBERT-snli-multinli-stsb` (768-d), fetched
from the Hugging Face hub on first use.

## 3. Reproducing the paper

### 3.1 Tables and figures, from the released CSVs

No training required — this regenerates every table and figure in the manuscript
and the supplement from `results/`:

```bash
python exp_basic/t31_make_tables.py     # all 14 LaTeX tables + number provenance
python exp_basic/t32_figs.py            # Fig. 1 (architecture) and Fig. 2
```

`results/number_provenance.csv` maps every printed number back to the CSV it
came from.

### 3.2 End-to-end, from the ontologies

```bash
bash exp_basic/run_pipeline_R1.sh --data_dir <output_dir> --dataset hpo \
     --protocol inductive --dim 256 --seed 0
```

`--data_dir` is required and the script refuses to write inside a frozen
artefact directory. The pipeline runs: download → build queries → encode text →
train the structural embedding → train the adapter → train the gate → build
indexes → evaluate.

The main-text results are the diagonal of a five-seed matrix over three
ontologies and two protocols; the fusion control adds BM25
(`exp_basic/t261_fusion.py`) and the ablation ladder is
`exp_basic/t262_alpha_ladder.py`.

## 4. Repository layout

```
src/hyem/          library: ontology parsing, embeddings, geometry, indexing,
                   candidate pooling, evaluation, statistics
scripts/           numbered pipeline stages 00–18
exp_basic/         experiment drivers, aggregation, table and figure generators
results/           the CSVs the paper's numbers are computed from
```

> **Why the package is called `hyem`.** The system was developed under an earlier
> name. The Python package, the artefact filenames and the `method` column values
> in the CSVs still use it, because those identifiers are load-bearing links
> between the released CSVs and the archived artefacts — renaming them would
> orphan the released results for no scientific gain. They are identifiers, not a
> claim about the method.

## 5. Reproduction pitfalls

These cost us time; they will cost you the same time if you skip them.

1. **HNSW must be seeded *and* single-threaded.** `hnswlib`'s graph construction
   is both randomised and multithreaded, so without `random_seed` **and**
   `num_threads=1` you get a different index binary on every build. The effect on
   metrics is at most 2e-3, but bit-level reproducibility is lost.
2. **`PYTHONHASHSEED=0` must be exported before the interpreter starts.** Setting
   it from inside the process is too late to have any effect.
3. **Pin torch to one thread for any timing measurement.**
4. **Run directories must encode the subset size**, or two scales of the same
   ontology collide and one is silently skipped.
5. **A shared GPU destroys timing and can deadlock.** With foreign CUDA contexts
   resident on the device, each host synchronisation cost us ~20 ms — about
   twenty times normal — and the training scripts synchronise once per step. A
   cell that takes 142 s on an idle GPU did not finish step 4 in fifteen minutes;
   the same cell finished end-to-end in 93 s on eight CPU threads. Running
   several cells concurrently deadlocked reproducibly. Run serially.
6. **Changing device requires re-running the whole comparison**, not adding new
   cells to an old set. The measured CPU-vs-GPU difference in aggregate Hits@10
   is 0.000–0.003, which is the same order as the smallest effects the paper
   discusses.

## 6. Hardware and expected cost

Everything in the paper runs on CPU. A single cell (one ontology, one protocol,
one dimension, one seed) takes roughly 1.5 minutes end-to-end on 8 CPU threads
at full ontology scale; the BM25 fusion matrix (30 cells) takes about 40 minutes;
the ablation ladder about 5 minutes. Peak resident memory is ~1.1 GiB at
`d=256`. A GPU is optional and, at batch size one, the sentence encoder is
actually slower on it.

## 7. Trained artefacts

This repository holds the code and the result CSVs. The trained artefacts are too
large for it and are archived separately, under a DOI:

> **https://doi.org/10.5281/zenodo.21737346**

That record contains, for all three ontologies, all three protocols and all five
seeds at the recommended configuration (Euclidean, `d=256`):

| tier | contents | size |
|---|---|---|
| `cast-models` | structural embeddings, query adapter, gate and discriminator, plus the configuration that produced each cell | 1.21 GiB |
| `cast-indexes` | prebuilt dense text index and the indexable-node restriction per cell | 0.93 GiB |

633 files, 2.1 GB compressed. `MANIFEST.tsv` maps every file to the (ontology,
protocol, seed) cell it came from; `SHA256SUMS` covers the archives. The index
tier can also be rebuilt from public resources — the encoder is
`pritamdeka/S-BioBERT-snli-multinli-stsb` (revision `21e0a55`) and the ontology
snapshots are pinned by version and checksum in Section 2.

## 8. Licence and citation

Released under the MIT licence (see `LICENSE`).

The paper is **under review**; citation details will be added once it is
published. Until then please cite this repository and the archived artefacts
(see `CITATION.cff`).
