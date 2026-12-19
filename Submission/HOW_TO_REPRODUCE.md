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
                    --name reproduce --model "lgbm 5/8/1 seeds=0,1,2 beta=0.7 stacker lam=0.6"
```

This writes `experiments/artifacts/model.joblib` and appends one line to
`experiments/results.csv`.

**Timing on 16 cores.** The first run also computes the RNA secondary-structure
cache, which is the slow part:

| step | time |
|---|---|
| ViennaRNA fold cache, 1686 sequences, 14 workers | ~17 min, once |
| cross-validation + final fit, 3 seeds, both head sets | ~40 min |
| **total, first run** | **~60 min** |
| subsequent runs (cache hit) | ~40 min |

Each fold fits seven heads x three seeds: three per-cell heads, plus one head
on the row mean of log2 and three on the deviation from it. The two sets are
blended in log2 space with `src/models.BETA = 0.7`, and a small linear stacker
then remixes the six resulting columns per cell type (`src/models.STACK_LAM`).
See those constants' comments for the measured curves, and
`docs/figs/beta_curve.png` / `docs/figs/gamma_grid.png` for the pictures.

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
| blend weight | `src/models.BETA = 0.7`, also stored inside `model.joblib` |
| stacker weight | `src/models.STACK_LAM = 0.6`; `W` itself is stored in `model.joblib` |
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
5/8/1, three seeds averaged, per-cell and mean/delta heads blended at
`beta = 0.7`:

| block | points | available |
|---|---|---|
| 1. IRES prediction accuracy (AUPRC) | 13.87 | 21 |
| 2. Quantitative activity, rank | 7.14 | 18 |
| 3. Quantitative activity, magnitude | 1.22 | 15 |
| 4. Cell-type discrimination | 16.92 | 21 |
| **total** | **39.15** | **75** |

Per cell type: mtubes AUPRC 0.560 / rho +0.228, tcell 0.793 / +0.428,
hepa 0.880 / +0.487. Spearman on the pair differences that block 4 scores:
+0.662, +0.867, +0.889.

The stacker's `W` is fitted on the out-of-fold matrix, and the score above is
measured with `W` refitted inside every fold (`train.nested_stack_oof`), so no
fold's labels reach the `W` that scores it.

Every run we have made is in `experiments/results.csv`.

> Block 3 is scored against `R_hi`, which the organisers measured on the
> *benchmark* actives. Those are tighter than the training actives, so a
> training-set CV RMSE compared to `R_hi` directly reads a flat zero even for a
> model with real signal. `src/scoring.score(..., local_s3_correction=True)`
> rescales for this and must be used for anything scored on the training set —
> and must be off against real benchmark labels. See `CLAUDE.md` §4.4.
