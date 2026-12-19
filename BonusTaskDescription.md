# Bonus task — hepatocyte-specialized model

The organizer-specified cell type for the bonus task is **human hepatocytes** (`hepa`).

Build a specialized model that predicts IRES activity in human hepatocytes only, relative to
the PV IRES reference variant.

**Training data restriction.** Use only the hepatocyte reporter data — the `rel_hepa` column of
`Data/WinOmicsHack_YP_IRES_train.tsv` — as the model's training labels. The myotube and T-cell
measurements (`rel_mtubes`, `rel_tcell`) must not be used as training labels for this model.
Note that 88 training sequences have no hepatocyte measurement; only the 1,598 sequences
measured in hepatocytes carry a usable label here.

**Deliverables.** The same as for the main problem, on the hepatocyte benchmark data:

1. Predicted relative activities in the submission format.
2. A reproducible repository — README, pinned dependencies, fixed seed, and an inference script.

**Scoring.** The same metrics as the main task, except cell-type discrimination, which does not
apply to a single-cell-type model: IRES prediction accuracy, activity rank, and activity
magnitude, up to 3 extra points each — up to 9 bonus points in total.

The bonus task is optional and does not replace the main problem.

## Tip for participants

If you do not manage to build a specialized model that performs better than your general one,
you lose nothing. In that case the hepatocyte predictions from your main-task submission (the
`rel_hepa` column of your general model) will be used to score the bonus points instead.

Attempting the bonus therefore carries no risk: submit the specialized model if it helps, and
fall back on your main-task hepatocyte predictions if it does not.
