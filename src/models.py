"""The baseline model and its calibration, carried over from the original notebook.

One LightGBM regressor per cell type on log2 activity, then a calibration of
"one shared slope, one offset per cell type".

Why that shape of calibration, and not a per-cell slope: blocks 1, 2 and 4 are
rank based, so a shared positive slope with per-cell offsets leaves all three
rankings untouched — including block 4, where the pair difference maps to
`a * delta + const`, which is monotone in delta. Only block 3 moves. A per-cell
slope would reorder block 4's deltas and cost up to 21 points to buy a few on
block 3. Don't.

For a fixed slope the offset that minimises RMSE is the mean residual, in closed
form, so the whole fit is a one-dimensional search over the slope.
"""

import numpy as np

import lightgbm as lgb

from .data import CELLS
from .scoring import KAPPA, R_HI, R_LO, clip01, constant_predictor_rmse

SEED = 0

#: Baseline LightGBM hyper-parameters, verbatim from the original notebook.
PARAMS = dict(n_estimators=600, learning_rate=0.04, num_leaves=31,
              min_child_samples=20, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.4, verbose=-1, random_state=SEED, n_jobs=-1)

#: Training weight given to the true actives of each cell type (inactives get 1).
#:
#: Blocks 2 and 3 are scored on true actives only, but an unweighted regression
#: spends most of its capacity telling -6 from -7 among the inactives, which no
#: block rewards. Upweighting the actives moves capacity to where the points
#: are, while the model still sees the inactives, which blocks 1 and 4 need.
#:
#: The weights differ per cell type because the gain tracks how rare the actives
#: are. Measured on the committed folds with kmer+positional+structure, a global
#: weight sweep gives 36.64 (w=1), 36.75 (2), 37.19 (3), 37.89 (5), 37.78 (8):
#: monotone up to about 5, then flat. Broken down, the gain is tcell's — its
#: Spearman among actives goes 0.330 -> 0.435 — with some for mtubes and none
#: for hepa, whose actives are already 56 % of the set. Weighting hepa actually
#: costs it: AUPRC 0.875 -> 0.866 at w=5, back to 0.875 at w=1. So hepa stays
#: unweighted, which also protects the bonus task, scored on hepa alone.
#:
#: A per-cell *weight* is safe in a way a per-cell calibration slope is not: it
#: changes what each head is fitted on, and does not reorder block 4's deltas.
ACTIVE_WEIGHTS = {"mtubes": 5.0, "tcell": 8.0, "hepa": 1.0}


#: Random seeds averaged over. Each head is an ensemble of these, differing
#: only by `random_state`; their predictions are averaged.
#:
#: This is variance reduction, not new signal, and it is worth more than any
#: feature set we added. On the committed folds with kmer+positional+structure
#: and the weights above: 37.99 with one seed, 38.51 with three — and every
#: block rises at once (S1 13.80->13.85, S2 6.74->6.93, S3 1.11->1.16,
#: S4 16.34->16.57), which is the signature of noise being averaged out rather
#: than of anything being learned. Idea from Mariana's notebook.
#:
#: Cost is linear: three seeds, three times the training time.
SEEDS = (0, 1, 2)


def fit_cell(X, y, params=None, weight_active: float = 1.0, seeds=None):
    """Fit one head on the rows where this cell type was measured.

    Returns a *list* of fitted regressors, one per seed; use `predict_cell` to
    average them. `weight_active` is the sample weight for rows with log2 > 0;
    the rest get 1.0. Pass `ACTIVE_WEIGHTS[cell]`.
    """
    seeds = SEEDS if seeds is None else seeds
    m = np.isfinite(y)
    Xm, ym = X[m], y[m]
    sw = np.where(ym > 0, weight_active, 1.0) if weight_active != 1.0 else None
    base = params or PARAMS
    return [lgb.LGBMRegressor(**{**base, "random_state": s}).fit(Xm, ym, sample_weight=sw)
            for s in seeds]


def predict_cell(head, X) -> np.ndarray:
    """Average the seed ensemble of one head. Accepts a bare model too."""
    if not isinstance(head, (list, tuple)):
        return head.predict(X)
    return np.mean([m.predict(X) for m in head], axis=0)


def predict_all(models, X) -> np.ndarray:
    """(n, 3) matrix of predicted log2 activity, column order = CELLS."""
    return np.column_stack([predict_cell(models[c], X) for c in CELLS])


def calibrate(z: np.ndarray, Y: np.ndarray, local_s3_correction: bool = True):
    """Fit the shared slope `a` and per-cell offsets `b` that maximise block 3.

    `z` are out-of-fold predicted log2 values, `Y` the measured ones (NaN where
    unmeasured). Returns `(a, b)` with `b` of length 3.

    With `local_s3_correction` the objective is the block-3 score *as it would
    read on the benchmark* — the training actives are more spread out than the
    benchmark actives, so scoring the raw RMSE against `R_HI` returns a flat
    zero for every slope and the search degenerates. See `scoring.score`.
    """
    act = np.isfinite(Y) & (Y > 0)
    ratio = {c: 1.0 for c in CELLS}
    if local_s3_correction:
        rhi_local = constant_predictor_rmse(Y, act)
        ratio = {c: R_HI[c] / rhi_local[c] for c in CELLS}

    def offsets(a):
        return np.array([(Y[act[:, i], i] - a * z[act[:, i], i]).mean()
                         for i in range(len(CELLS))])

    def s3(a, b):
        total = 0.0
        for i, c in enumerate(CELLS):
            resid = a * z[act[:, i], i] + b[i] - Y[act[:, i], i]
            rmse = np.sqrt(np.mean(resid ** 2)) * ratio[c]
            total += 5 * clip01((R_HI[c] - rmse) / (R_HI[c] - R_LO))
        return total

    best = (-1.0, 1.0, offsets(1.0))
    for a in np.linspace(0.02, 2.0, 400):
        b = offsets(a)
        v = s3(a, b)
        if v > best[0]:
            best = (v, a, b)
    return best[1], best[2]


def apply_calibration(z: np.ndarray, a: float, b: np.ndarray) -> np.ndarray:
    """Shared slope, per-cell offset."""
    return a * z + b


def constant_baseline(n: int) -> np.ndarray:
    """(n, 3) of the constant predictor `yhat = KAPPA[c]`.

    The floor that block 3 is measured against — a submission that does not
    beat this scores zero there. Useful as a sanity check, never as a submission.
    """
    return np.tile(np.array([KAPPA[c] for c in CELLS]), (n, 1))
