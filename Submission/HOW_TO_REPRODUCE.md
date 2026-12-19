# How to reproduce our submission

Everything below was run end to end from a clean `git clone` on Windows 11,
Python 3.11, 16 cores. No step needs a GPU.

---

## Why there is no `submission.csv` in this folder yet

`submission_template.csv` is an empty format template: 271 rows, **zero** of
which carry a `guid` or a `sequence`.

```
shape (271, 5)   columns [guid, sequence, rel_mtubes, rel_tcell, rel_hepa]
rows with a guid: 0   rows with a sequence: 0
```

The benchmark sequences have not been released, so there is nothing to predict
on. Rather than ship a file named `submission.csv` that was produced from the
*training* sequences — which has the right format, the right name and the right
location, and would be easy to submit by mistake — this folder holds the
reproduction instructions instead.

The moment the benchmark CSV arrives, one command produces the submission:

```bash
python -m src.predict <benchmark.csv> Submission/submission_DetransformedLatte.csv
```

The input needs only `guid` and `sequence`; any `rel_*` columns it carries are
ignored and overwritten.

---

## 1. Environment

```bash
git clone https://github.com/tmazko/OmicsHack_YP_IRES.git
cd OmicsHack_YP_IRES
conda env create -f environment.yml
conda activate ires
```

Versions are pinned exactly (`environment.yml`). The two that are easy to miss
and without which the `structure` feature set cannot be built at all:
`ViennaRNA==2.8.0` and `pyarrow==26.0.1`.

Without conda:

```bash
python -m venv .venv && . .venv/Scripts/activate      # Linux/macOS: . .venv/bin/activate
pip install numpy==2.4.6 pandas==3.1.2 scipy==1.17.1 scikit-learn==1.9.1 \
            lightgbm==4.7.0 joblib==1.6.0 threadpoolctl==3.8.0 \
            ViennaRNA==2.8.0 pyarrow==26.0.1
```

## 2. Train

```bash
python -m src.train --sets kmer positional structure \
                    --name reproduce --model "lgbm-per-cell w=5/8/1 seeds=0,1,2"
```

This writes `experiments/artifacts/model.joblib` and appends one line to
`experiments/results.csv`.

**Timing on 16 cores.** The first run also computes the RNA secondary-structure
cache, which is the slow part:

| step | time |
|---|---|
| ViennaRNA fold cache, 1686 sequences, 14 workers | ~17 min, once |
| cross-validation + final fit, 3 seeds | ~27 min |
| **total, first run** | **~45 min** |
| subsequent runs (cache hit) | ~27 min |

The cache lands in `experiments/artifacts/structure.parquet`, keyed by a hash
of the sequence, and is **not** in git (it is a 600 KB derived artifact). It is
rebuilt automatically when missing. To build it on its own first:

```bash
python -m src.features.structure        # progress to stderr
```

## 3. Predict

```bash
python -m src.predict benchmark.csv Submission/submission_DetransformedLatte.csv
```

Output columns are exactly `guid,sequence,rel_mtubes,rel_tcell,rel_hepa`.
Values are ratios relative to the PV IRES reference — finite and strictly
positive, enforced in `src/submission.validate()`, because the scorer takes
`log2` of each one.

## 4. Determinism

| what | where |
|---|---|
| model seeds | `src/models.SEED = 0`, `src/models.SEEDS = (0, 1, 2)` |
| fold seed | `src/cv.SEED = 0` |
| CV split | `experiments/folds.csv`, committed — generated once and never regenerated |
| paths | `src/paths.py` only; override the root with `IRES_ROOT` |

No absolute paths anywhere outside `src/paths.py`, so the same commands work on
a laptop and on a Colab runtime that only has a clone:

```python
import os; os.environ["IRES_ROOT"] = "/content/repo"
```

LightGBM is not bit-reproducible across different thread counts, so a total can
move by a few tenths between machines. We treat anything under one point as
noise.

## 5. Cross-validated score

Out-of-fold on the committed folds, `kmer+positional+structure`, active weights
5/8/1, three seeds averaged:

| block | points | available |
|---|---|---|
| 1. IRES prediction accuracy (AUPRC) | 13.85 | 21 |
| 2. Quantitative activity, rank | 6.93 | 18 |
| 3. Quantitative activity, magnitude | 1.16 | 15 |
| 4. Cell-type discrimination | 16.57 | 21 |
| **total** | **38.51** | **75** |

Every run we have made is in `experiments/results.csv`.

> Block 3 is scored against `R_hi`, which the organisers measured on the
> *benchmark* actives. Those are tighter than the training actives, so a
> training-set CV RMSE compared to `R_hi` directly reads a flat zero even for a
> model with real signal. `src/scoring.score(..., local_s3_correction=True)`
> rescales for this and must be used for anything scored on the training set —
> and must be off against real benchmark labels. See `CLAUDE.md` §4.4.
