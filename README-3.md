# IRES activity prediction for circular RNA

KSE Winter Omics Hackathon 2026 — partner Yuria-Pharm (YP Biotech).

An *in silico* screening pipeline that takes an arbitrary RNA sequence and a target
cell type and predicts its activity as an IRES, relative to the PV IRES reference,
in myotubes, CD8+ T cells and hepatocytes.

## Running it

```bash
conda env create -f environment.yml && conda activate ires
python ires.py predict benchmark.csv submission_TEAM.csv
```

`benchmark.csv` is the submission template without predictions; `guid` and
`sequence` are the only columns read. The output carries
`guid,sequence,rel_mtubes,rel_tcell,rel_hepa`, as ratios, finite and strictly
positive.

To reproduce training from scratch (about two minutes, CPU only):

```bash
python ires.py train     # rewrites model.joblib, prints the cross-validated score
```

`model.joblib` is committed, so inference runs without retraining. The seed is
fixed (`SEED = 0`).

## Architecture

A single gradient-boosted model per cell type over a shared sequence
representation, followed by one global recalibration step.

1. **Features.** 5-mer composition (1024 dimensions, length-normalised) plus
   sequence length and GC content. Everything is computed from the sequence
   alone, because the benchmark supplies `guid` and `sequence` and nothing else —
   the `family` and `taxonomy` columns of the training file cannot be joined at
   inference time. k-mer composition recovers most of that signal implicitly,
   since related viruses share compositional profiles.
2. **Three LightGBM regressors**, one per cell type, trained on `log2` activity.
   Rows with a missing hepatocyte reading (88 of 1686) are dropped for that
   cell type only. True actives carry a sample weight of 3 (`W_ACT`): blocks 2
   and 3 are scored on actives alone, while 88% of the training rows are
   inactive and pull predictions for the actives down. The weight is worth
   roughly +0.4 to +1.0 points depending on the run. Each head is an average
   over three seeds (`SEEDS`), which is variance reduction rather than new
   signal: it lifted every rank-based block at once, by about +0.6.
3. **Affine recalibration** (`calibrate`). Blocks 1, 2 and 4 of the scoring are
   rank based, so a common positive slope with per-cell offsets leaves all three
   untouched — including block 4, where the pair difference maps to
   `a·Δ + const`, monotone in `Δ`. Only block 3, the log2 RMSE on true actives,
   is affected, so the slope and offsets are fitted against block 3 directly.
   For a fixed slope the optimal offset is the mean residual in closed form,
   which reduces the fit to a one-dimensional search. Verified empirically:
   applying it changes blocks 1, 2 and 4 by zero and cuts the RMSE on actives
   roughly threefold.

`K = 5` was selected on cross-validation against `K = 3`, `4` and `3+4+5`.
Reverse-complement augmentation was deliberately not used: RNA is single
stranded and IRES activity is strand-specific, so the reverse complement is a
different molecule, not the same element.

## Validation

`GroupKFold(n_splits=5)` grouped by the `cluster` column, matching how the
benchmark split was constructed. Scores are computed once over the assembled
out-of-fold predictions rather than averaged across folds, because blocks 1 and
4 are non-linear in sample size.

`score()` in `ires.py` reimplements all four blocks from
`Submission/scoring_leaflet.pdf`. Out-of-fold result:

| block | points | available |
|---|---|---|
| 1. IRES prediction accuracy (AUPRC) | 13.38 | 21 |
| 2. Quantitative activity, rank | 6.77 | 18 |
| 3. Quantitative activity, magnitude | 0.00 | 15 |
| 4. Cell-type discrimination | 16.40 | 21 |
| **total** | **36.55** | **75** |

RMSE on actives: mtubes 0.659, tcell 0.761, hepa 0.431. LightGBM is not bit
reproducible across machines with different thread counts, so the total moves
by a few tenths between runs; the same configuration scores 36.97 on a
four-core machine. Hyperparameters were swept (deeper, slower, more
regularised) and the configuration above won; the spread across the sweep was
under one point, which says the ceiling here is the data rather than the
model.

Block 3 reads as zero locally, but this understates it. The published `R_hi`
constants are the constant predictor's error on the *benchmark* actives, whose
spread is tighter than the training set's. Recomputed on the training actives
the same constant predictor gives 0.661 / 0.768 / 0.435, so the model does beat
one number per cell type on all three — narrowly.

## Cell-type differences

Three separate heads over a shared representation, each trained on its own cell
type, with the pairwise difference taken at prediction time. No cell-type
embedding or conditioning layer is used: with exactly three cell types, any
cell-type descriptor is a three-level categorical variable, which separate heads
already represent exactly.

This is where most of the measured signal is: block 4 scores 16.16 of 21 from
plain compositional features. The per-pair Spearman values are 0.46
(mtubes−tcell), 0.83 (mtubes−hepa) and 0.88 (tcell−hepa).

## Additional descriptors

The bulk RNA-seq extension dataset was evaluated and not used. With three cell
types a descriptor derived from it collapses to a three-level categorical
variable, which the separate heads already capture; it would add information
only for generalising to a cell type absent from training, which the benchmark
does not ask for. The RNA-seq would become load-bearing the moment a fourth cell
type entered the problem, and that is the form in which it is worth adding.

## Dataset augmentation

No external sequences were added. IRESite, Rfam and published MPRA studies carry
no activity labels relative to PV IRES in these three cell types, so they cannot
inform blocks 2, 3 or 4 at all, and would contribute to block 1 only as a weak
presence/absence prior. The task description also notes that activity in a
linear bicistronic reporter is a poor predictor of activity in a circular
context, and most large public IRES screens are bicistronic — so those labels
are measuring a different quantity from the training set's.

## Limitations and failure modes

**The activity threshold is not comparable across cell types.** Everything is
measured relative to PV IRES, and PV is not equally strong in the three cell
types. In myotubes the median library member sits 34-fold below the reference
and 12% clear `log2 > 0`; in hepatocytes the median sits at +0.15 and 56% clear
it. The threshold falls in the middle of the hepatocyte distribution, so
`active_hepa` largely encodes position relative to a weak reference rather than
the presence of IRES activity. Predictions for hepatocytes should not be read as
predictions of IRES activity in hepatocytes.

**Block 4 is mostly a myotube and T-cell problem.** Hepatocyte activity has
roughly a third of the spread of the other two (sd 1.1 against 2.7), so the
pairwise difference is dominated by the other term: Spearman between
`Δ(hepa − mtubes)` and `−log2_mtubes` alone is 0.944. The cell-type
discrimination block therefore rewards accuracy in myotubes and T cells far more
than it rewards modelling hepatocytes.

**Apparent anti-correlation between hepatocytes and the other cell types is an
aggregation artefact.** Pooled across the training set, `log2_hepa` correlates
at −0.36 with `log2_mtubes`. Within Picornaviridae alone the correlation is
*positive*, +0.22. The negative pooled figure arises because non-picornaviral
families are dead in myotubes and T cells while sitting near zero in
hepatocytes. Any conclusion about liver-specific biology drawn from the pooled
correlation would be wrong.

**Taxonomy is learned implicitly and cannot be audited.** Compositional features
let the model separate viral families, which is most of what drives block 4, but
the model has no explicit notion of IRES structural class (groups I–IV and their
differing ITAF requirements). A benchmark sequence from a family absent in
training has no reliable prediction, which is precisely the metagenomic
screening case the pipeline is ultimately meant for. Measured within-family
ranking is weak: among true actives in myotubes the Spearman is 0.09.

**No secondary structure, and adding it did not help.** IRES activity is
determined by tertiary structure, and single substitutions can abolish it, so
thermodynamic descriptors were tried: ViennaRNA minimum free energy, ensemble
free energy, ensemble diversity (mean base-pair distance), their
length-normalised forms, and window MFE at both ends. Ten features, same split,
same weighting:

| features | S1 | S2 | S3 | S4 | total |
|---|---|---|---|---|---|
| k-mer only | 13.49 | 6.74 | 0.00 | 16.13 | 36.35 |
| k-mer + fold | 13.46 | 6.68 | 0.00 | 15.96 | 36.10 |
| fold only | 9.65 | 4.74 | 0.00 | 12.38 | 26.77 |

Folding features add nothing on top of composition. They are not worthless —
ten of them alone reach 26.77, over two thirds of the full model — but that
signal is already inside the k-mers. Minimum free energy and ensemble diversity
are global scalars largely set by base composition, since G-C pairing is
stronger than A-U, so a compositional model predicts them implicitly. What
would actually matter — which structural domains are present, whether there is
a pseudoknot, the topology of the fold — is in neither representation. Both are
blind to the same thing, and the difference between them is quantitative rather
than qualitative. ViennaRNA is therefore not a dependency, and inference stays
fast.

**Stacking across cell types makes the model worse.** Feeding each head the
other two heads' out-of-fold predictions was tried and dropped: it costs about
two points, almost all of it in block 4 (16.16 to 14.50). The three heads read
the same features, so a neighbour's prediction carries no new information, but
it is a strong correlated feature that the second layer leans on. The heads'
predictions converge, the pairwise difference flattens, and exactly the
quantity block 4 measures is destroyed.

**Magnitude prediction is barely above a constant.** Block 3 compares against a
single number per cell type, and the model clears that bar by a few hundredths
of a log2 unit. It should be treated as not solved.

## Files

| file | |
|---|---|
| `ires.py` | pipeline, scoring reimplementation, inference entry point |
| `model.joblib` | trained models and calibration constants |
| `environment.yml` | pinned environment |
| `data/` | organizer-provided training set |

Organizer-provided task description, training data, benchmark template and
scoring leaflet belong to Yuria-Pharm (YP Biotech) or the corresponding rights
holders.
