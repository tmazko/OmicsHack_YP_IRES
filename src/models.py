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


def fit_cell(X, y, params=None):
    """Fit one regressor on the rows where this cell type was measured."""
    m = np.isfinite(y)
    return lgb.LGBMRegressor(**(params or PARAMS)).fit(X[m], y[m])


def predict_all(models, X) -> np.ndarray:
    """(n, 3) matrix of predicted log2 activity, column order = CELLS."""
    return np.column_stack([models[c].predict(X) for c in CELLS])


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
