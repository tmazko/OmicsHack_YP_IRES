# KSE Winter Omics Hackathon 2026 — Finding New IRES Elements for Circular RNA

Partner: **Yuria-Pharm (YP Biotech)**

This repository holds the task description and the dataset for the KSE Winter Omics Hackathon 2026 challenge: design of  *in silico* screening pipeline that takes an arbitrary RNA sequence and a target cell type and predicts
the sequence's activity as an **IRES** (internal ribosome entry site), expressed **relative to a
PV IRES reference variant**, at a scale usable for metagenomic screening.

## Repository contents

```
src/              the pipeline — data, folds, features, models, scoring, inference
notebooks/        one per author; thin wrappers over src/
experiments/      folds.csv (the committed CV split) and results.csv (the run log)
docs/             write-ups (see below)
CLAUDE.md         task, scoring, traps and team conventions — read this first

Task/        Winter Omics Hackathon — IRES for circRNA CellTypes-UpdatedScoring.docx
             BonusTaskDescription.md             hepatocyte-specialized bonus model
Data/        WinOmicsHack_YP_IRES_train.tsv      MPRA training set (organizer-provided)
Submission/  submission_template.csv             empty submission template
             scoring_leaflet.pdf                 exact scoring formulas and constants
Extension datasets/
  extension_rnaseq/                              bulk RNA-seq profiles of the three cell types
```

### Write-ups

| document | what it holds |
|---|---|
| [docs/RESULTS.md](docs/RESULTS.md) | **start here** — result, what worked, what did not, limitations, open items (UA) |
| [docs/warmup.md](docs/warmup.md) | the warm-up: external IRES set from Rfam, negative-set design, what it scored |
| [docs/findings.md](docs/findings.md) | EDA write-up for the biologist: ITAF profiles, correlations, open questions (UA) |
| [docs/exp_ppt.md](docs/exp_ppt.md) | poly-pyrimidine tract: accessibility, family confound, Simpson's paradox (UA) |
| [docs/session_log.md](docs/session_log.md) | chronological log of every run and decision (UA) |
| [docs/plan_score_improvement.md](docs/plan_score_improvement.md) | measured comparison of model families and architectures (UA) |
| [Submission/HOW_TO_REPRODUCE.md](Submission/HOW_TO_REPRODUCE.md) | exact commands, timings and determinism checklist |

## Data

### Training set — `Data/WinOmicsHack_YP_IRES_train.tsv`

MPRA measurements from YP Biotech of relative potency vs. a PV IRES variant in three cell
types: **mtubes** (myotubes), **tcell**, **hepa** (hepatocytes).

- 1,686 sequences, grouped into 1,522 sequence-identity clusters
- 1,598 sequences measured in all three cell types; 88 measured in two

- Taxonomy is inferred and not soourced from the original sequence sources


| column                                              | meaning                                                           |
| --------------------------------------------------- | ----------------------------------------------------------------- |
| `guid`                                              | sequence identifier                                               |
| `sequence`                                          | RNA element, DNA alphabet                                         |
| `length`, `cluster`                                 | length in nt; identity cluster id (**use for grouped CV splits**) |
| `rel_mtubes`, `rel_tcell`, `rel_hepa`               | measured activity relative to PV IRES (ratio)                     |
| `log2_mtubes`, `log2_tcell`, `log2_hepa`            | log2 of the above                                                 |
| `active_*`                                          | 1 if `log2 > 0`                                                   |
| `n_celltypes_active`, `n_celltypes_measured`        | summary counts                                                    |
| `organism`, `approx_organism`, `family`, `taxonomy` | inferred annotation (should be checked)                           |


### Extension dataset — `Extension datasets/extension_rnaseq/`

Bulk RNA-seq baseline profiles for the three cell types, as a source of cell-type descriptors.
**Optional**: it changes nothing about the task, the benchmark or the scoring.

| cell type    | submission column | GEO series | samples | material                                                       |
| ------------ | ----------------- | ---------- | ------- | -------------------------------------------------------------- |
| myotubes     | `rel_mtubes`      | GSE81965   | 5       | donor muscle precursor cells differentiated in vitro, 0 h       |
| hepatocytes  | `rel_hepa`        | GSE146023  | 3       | cryopreserved primary human hepatocytes, day 4 in culture       |
| CD8+ T cells | `rel_tcell`       | GSE245739  | 5       | primary CD8+ T cells, 5 donors, control construct, unstimulated |

13 samples over 39,376 genes. These are NCBI's uniformly computed GEO counts — one pipeline,
one reference, one set of row identifiers — so the three matrices concatenate directly. Rows
are Entrez GeneIDs, columns are GSM accessions.

Files: per-cell-type count matrices, `counts_all_celltypes.tsv` (all 13 samples),
`sample_metadata.tsv`, `gene_info.tsv` (GeneID to symbol) and `README_extension_rnaseq.md`,
which covers the caveats. In short: the counts are **raw** — normalise (CPM, TMM, DESeq2 size
factors) before comparing anything, as sequencing depth differs between the series — the
purpose is **qualitative** (which genes are on in each cell type), not a calibrated measure of
expression differences, and the gene symbols are a convenience mapping, not authoritative.

## The pipeline

```bash
conda env create -f environment.yml && conda activate ires

python -m src.train                                        # cross-validate, fit, save
python -m src.predict benchmark.csv submission_TEAM.csv    # inference
```

`benchmark.csv` is the submission template without predictions: `guid` and
`sequence` are the only columns read. Output is
`guid,sequence,rel_mtubes,rel_tcell,rel_hepa` — ratios, finite and strictly
positive. Seeds are fixed (`src/models.SEED`, `src/cv.SEED`).

Paths come from one place. `src/paths.py` reads `IRES_ROOT` from the
environment and falls back to the repository, so the same code runs locally and
on a Colab runtime that only has a `git clone`.

### Architecture

One gradient-boosted regressor per cell type over a shared sequence
representation, then a single global recalibration.

1. **Features** (`src/features/`, a registry of `add(df)` functions). 5-mer
   composition, positional composition by thirds and fifths, and RNA secondary
   structure. Everything is computed from the sequence alone: the benchmark
   supplies `guid` and `sequence`, so `family` and `taxonomy` cannot be joined
   at inference time and are forbidden as inputs.

2. **Three LightGBM heads**, one per cell type, on `log2` activity. Missingness
   is masked per cell type, never imputed and never dropped by row: the 88
   sequences without a hepatocyte reading are 86 Picornaviridae with a 61 %
   myotube active rate against a 12.3 % base rate, so they are an enriched
   sub-library rather than random dropout.

   True actives carry a training weight of 5 / 8 / 1 for myotubes / T cells /
   hepatocytes. Blocks 2 and 3 are scored on actives only, while most rows are
   inactive, so an unweighted fit spends its capacity telling −6 from −7, which
   no block rewards. The weight is worth about +1.3 points, and the gain tracks
   how rare the actives are — hepatocytes, already 56 % active, gain nothing and
   lose AUPRC when weighted, so they stay at 1.

3. **A second set of heads, on the contrast between cell types**
   (`src/models.fit_multitask`). Each head above is fitted on one cell type
   alone, so nothing in them is fitted on the *difference* between cell types —
   which is exactly what block 4 scores. One head learns the row mean of `log2`
   and three learn the deviation from it. The two sets are blended in log2
   space with a single shared weight, `models.BETA = 0.7`; a per-cell weight
   would be a per-cell slope and would reorder block 4. Worth +0.15, adopted on
   the shape of the whole beta curve rather than on one comparison.

4. **A linear stacker over both sets** (`src/models.fit_stacker`). One
   least-squares model per cell type over the six out-of-fold columns, so each
   cell type learns its own mix *and* how much to borrow from the other two,
   instead of one shared `BETA` deciding for all three. Mixed back in with
   `models.STACK_LAM = 0.6`. Worth +0.49 — the only change where blocks 2 and 4
   rose together. `W` is fitted on out-of-fold predictions and refitted inside
   every fold when scoring, so no fold's labels reach the `W` that scores it;
   refitting `W` on shuffled labels collapses the total to 36.37.

5. **Affine recalibration** (`src/models.calibrate`). Blocks 1, 2 and 4 are rank
   based, so one shared positive slope with per-cell offsets leaves all three
   untouched — including block 4, where the pair difference maps to
   `a·Δ + const`, monotone in `Δ`. Only block 3 moves, so the slope is fitted
   against block 3 directly. A *per-cell* slope would reorder block 4 and is
   never used; a per-cell *weight* (above) is safe, because it changes what each
   head is fitted on rather than how the outputs compare.

### Validation

`GroupKFold(n_splits=5)` grouped by `cluster`, written once to
`experiments/folds.csv` and read from there afterwards, so four people compare
scores on one split. Within multi-member clusters, labels agree 76.6 % of the
time against a 36.9 % permutation null (p < 0.001): a plain `KFold` puts
near-duplicates on both sides and inflates every number.

`src/scoring.py` reimplements all four blocks from the leaflet. Scores are
computed once over the assembled out-of-fold predictions, not averaged across
folds, because blocks 1 and 4 are non-linear in sample size.

**One correction matters.** `R_hi` is the constant predictor's error on the
*benchmark* actives, which are tighter than the training actives (0.4911 /
0.6976 / 0.3858 against 0.6614 / 0.7677 / 0.4345). Comparing a training CV RMSE
to `R_hi` directly reads a flat zero even for a model with real signal. Pass
`local_s3_correction=True` when scoring CV predictions; leave it off against
real benchmark labels.

### Result

Out-of-fold on the committed folds, `kmer+positional+structure`, 5/8/1 weights,
three seeds, both head sets at `beta = 0.7`, stacker at `lam = 0.6`:

| block | points | available |
|---|---|---|
| 1. IRES prediction accuracy (AUPRC) | 13.87 | 21 |
| 2. Quantitative activity, rank | 7.14 | 18 |
| 3. Quantitative activity, magnitude | 1.22 | 15 |
| 4. Cell-type discrimination | 16.92 | 21 |
| **total** | **39.15** | **75** |

How it got there, and the nine things that did not work, are in
[docs/RESULTS.md](docs/RESULTS.md):

| step | total |
|---|---|
| 5-mers + LightGBM per cell type | 36.29 |
| + positional composition, + secondary structure | 36.64 |
| + training weight on the actives (5/8/1) | 37.99 |
| + three seeds averaged | 38.51 |
| + mean/delta heads, `beta = 0.7` | 38.66 |
| + linear stacker, `lam = 0.6` | **39.15** |

Every run is in `experiments/results.csv`. LightGBM is not bit-reproducible
across thread counts, so totals move by a few tenths between machines; we treat
anything under one point as noise.

## Limitations and failure modes

**Magnitude prediction is barely above a constant.** Block 3 compares against a
single number per cell type and we clear it by hundredths of a log2 unit. Treat
it as unsolved.

**Secondary structure was added and did not help.** IRES activity is set by
tertiary structure, so 45 ViennaRNA descriptors were built — MFE, ensemble free
energy and diversity, fold topology, `RNAplfold` accessibility by region, the
3′-terminal fold, start-codon geometry, polypyrimidine-tract exposure:

| features | S1 | S2 | S3 | S4 | total |
|---|---|---|---|---|---|
| k-mer | 13.21 | 5.99 | 0.93 | 16.16 | 36.29 |
| structure only | 10.45 | 3.48 | 0.29 | 12.40 | 26.62 |
| k-mer + structure | 13.38 | 6.04 | 0.88 | 16.15 | 36.44 |

Blocks 2 and 3 did not move; block 3 went down. Importance confirms it is not a
computation bug — structure is offered and mostly declined, at 7.3 / 5.7 / 4.4 %
of total gain. The strongest single feature overall is `CCC` in the 5′ third,
with length behind it, and `kmer_CCCAC`, `w_first100_fracC` and `s3_0_diCC` are
the same fact written three ways. MFE and ensemble diversity are global scalars
largely set by base composition, since G–C pairing is stronger than A–U, so a
compositional model already predicts them. What would matter — which structural
domains are present, whether there is a pseudoknot, the fold's topology — is in
neither representation. An independent implementation by a second team member
reached the same conclusion with a different ten-feature set.

**The hepatocyte anti-correlation is largely an aggregation artefact.** Pooled,
`log2_hepa` correlates −0.36 with `log2_mtubes`. Within Picornaviridae alone it
is **+0.22**; within Flaviviridae −0.65, within unannotated −0.57. The pooled
figure is substantially driven by family composition — non-picornaviral families
are dead in myotubes and T cells while sitting near zero in hepatocytes. The
ITAF expression differences in the extension RNA-seq are real, but the pooled
correlation does not demonstrate them, and no liver-specific mechanism should be
claimed from it.

**Block 4 rewards myotubes and T cells, not hepatocytes.** Hepatocyte activity
has about 40 % of the spread of the other two (sd 1.10 against 2.55 and 2.64),
so the pairwise difference is dominated by the other term: Spearman between
`Δ(hepa − mtubes)` and `−log2_mtubes` alone is 0.944, against 0.561 for
`log2_hepa`.

**The activity threshold is not comparable across cell types.** Everything is
relative to PV IRES, and PV is not equally strong in the three. In myotubes the
median library member sits far below the reference and 12 % clear `log2 > 0`; in
hepatocytes the median sits at +0.15 and 56 % clear it. The threshold falls in
the middle of the hepatocyte distribution, so `active_hepa` encodes position
against a weak reference more than the presence of IRES activity.

**Taxonomy is learned implicitly and cannot be audited.** Compositional features
let the model separate viral families, which is most of what drives block 4, but
it has no explicit notion of IRES structural class (types I–IV and their
differing ITAF requirements). A benchmark sequence from a family absent in
training has no reliable prediction — which is exactly the metagenomic screening
case this is ultimately for.

**The extension RNA-seq is not used.** With three cell types, any descriptor
derived from it collapses to a three-level categorical variable, which separate
heads already represent exactly. It would carry information only for
generalising to a cell type absent from training, and that is the form in which
it is worth adding.

**No external sequences were added.** IRESite, Rfam and published MPRA studies
carry no activity labels relative to PV IRES in these three cell types, so they
cannot inform blocks 2, 3 or 4, and would contribute to block 1 only as a weak
presence/absence prior. Most large public IRES screens are bicistronic, and the
task description notes that bicistronic activity predicts circular activity
poorly — those labels measure a different quantity.


## Deliverables

**Warm-up (not scored).** [docs/warmup.md](docs/warmup.md) — 32 Rfam IRES families, 3257
positives after de-duplication, three negative sets (dinucleotide-preserving shuffles, reverse
complements, RefSeq viral CDS fragments), with composition, length, GC and MFE tables.
Distributions of length, GC, MFE per nucleotide and poly-pyrimidine tract are plotted in
`docs/figs/warmup_sets.png` and `warmup_negatives.png`.

**Main problem.** The screening pipeline, plus:

1. `submission_[Team].csv` — ⏸️ **not produced yet: the benchmark set has not been released.**
   `Submission/submission_template.csv` is 271 rows with no `guid` and no `sequence`. One
   command produces the file the moment the data arrives; the inference path is verified from
   a clean clone.
2. A reproducible repository — README.md, environment.yml, fixed seed, and an
   inference script taking submission-formatted CSV (without predictions) and writing the submission format.

**Bonus (optional).** Hepatocytes. `models.fit_cell()` trains each head on its own cell type's
labels only, so the hepatocyte head has never seen `rel_mtubes` or `rel_tcell` — the constraint
holds by construction. Current estimate ≈ 4.0 / 9 on CV.

## Submission format

One row per benchmark sequence:

```
guid,sequence,rel_mtubes,rel_tcell,rel_hepa
```

Predictions are **ratios, not logarithms**, and must be **finite and strictly positive** — every
score is computed on their log2.

## Scoring (75 automatic + 15 presentation + up to 9 bonus)

With `y = log2 r`, actives `A_c = {i : y_i,c > 0}`, and `π_c` the active fraction in cell type `c`:

| block                       | points               | metric                                                                                                          |
| --------------------------- | -------------------- | --------------------------------------------------------------------------------------------------------------- |
| 1. IRES prediction accuracy | 21 (7 per cell type) | `7 · clip((AUPRC_c − π_c)/(1 − π_c), 0, 1)`, all sequences ranked by the submitted value                        |
| 2. Activity, rank           | 18 (6 per cell type) | `6 · clip(ρ_c, 0, 1)`, Spearman on true actives                                                                 |
| 3. Activity, magnitude      | 15 (5 per cell type) | `5 · clip((R_hi_c − RMSE_c)/(R_hi_c − R_lo), 0, 1)`, log2 RMSE on true actives                                  |
| 4. Cell-type discrimination | 21                   | `21 · clip(mean ρ_Δ, 0, 1)` over Spearman of Δlog2 across the pairs (mtubes,tcell), (mtubes,hepa), (tcell,hepa) |
| 5. Presentation             | 15                   | 5 min: architecture, validation, explicit limitations and failure modes                                         |

Constants (`Submission/scoring_leaflet.pdf`): `R_lo = 0.1247` (assay floor, 15 % RSD over n=3 replicates in log2 units), and per cell type

| cell type | column | `R_hi` | `κ` |
|---|---|---|---|
| mtubes | `rel_mtubes` | 0.4911 | 0.8518 |
| tcell | `rel_tcell` | 0.6976 | 1.0658 |
| hepa | `rel_hepa` | 0.3858 | 0.6422 |

`R_hi_c` is the log2 RMSE of the constant predictor `ŷ = κ_c` (mean log2 activity of training
actives).

## License / data use

Organizer-provided task description, MPRA training data, benchmark template and scoring leaflet
belong to Yuria-Pharm (YP Biotech) or corresponding rights holders and are used here for the educational purposes only. Check with the organizers before redistributing them.

## For the organizers: reproducing the final model

The final model is the `src/` pipeline, not a notebook. The trained bundle
(`experiments/artifacts/model.joblib`) is not in git, so it has to be retrained
after cloning:

```bash
conda env create -f environment.yml && conda activate ires

# train the final model (~60 min on 16 cores the first time, no GPU)
python -m src.train --sets kmer positional structure \
                    --name reproduce --model "lgbm 5/8/1 seeds=0,1,2 beta=0.7 stacker lam=0.6"

# predict: input needs only guid,sequence
python -m src.predict benchmark.csv Submission/submission_DetransformedLatte.csv
```

Pass `--sets kmer positional structure` explicitly: running `python -m src.train`
without it trains the 5-mer baseline only. The NT-500m embeddings (`plm` set)
are intentionally not part of the final model. Expected CV score: **39.15 / 75**.
Full details: [Submission/HOW_TO_REPRODUCE.md](Submission/HOW_TO_REPRODUCE.md).
