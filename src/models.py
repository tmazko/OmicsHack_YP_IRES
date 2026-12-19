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


# ---------------------------------------------------------------------------
# mean/delta heads, and the blend with the per-cell heads above
# ---------------------------------------------------------------------------

#: Weight of the per-cell heads in the final blend; the mean/delta heads get
#: `1 - BETA`. One shared beta for all three cell types, never one per type:
#: a per-type blend weight is a per-type slope, which reorders block 4's pair
#: differences and puts 21 points at risk to buy a fraction of one elsewhere.
#:
#: Why a second set of heads at all. The per-cell heads are fitted on each cell
#: type independently, so nothing in them is fitted on the *difference* between
#: cell types -- which is exactly what block 4 scores. The mean/delta heads fit
#: one head on the row mean of log2 and one per cell on the deviation from it,
#: so the deviation head's whole job is the between-type contrast.
#:
#: Measured on the committed folds with kmer+positional+structure, blending in
#: log2 space (`docs/figs/beta_curve.png`, eight rows in results.csv):
#:
#:   beta   0.0    0.2    0.4    0.5    0.6    0.7    0.8    1.0
#:   total 37.46  37.99  38.42  38.55  38.64  38.66  38.63  38.51
#:
#: The gain over beta=1 is only +0.15, below the 0.3 we treat as noise for a
#: single comparison -- but this is a curve, not a comparison. It rises
#: monotonically to 0.7 and falls after, and five consecutive points sit above
#: 38.51. The blocks confirm the mechanism rather than noise: S4 rises
#: monotonically as beta falls (16.58 -> 16.96, the highest S4 we have seen)
#: while S2 falls with it (6.93 -> 5.99). Four blocks, four different optima,
#: and 0.7 is their compromise.
#:
#: 0.7 rather than 0.6: the plateau 0.6-0.8 is flat to within 0.03, an earlier
#: run of the same experiment peaked at 0.6 and this one at 0.7, so the middle
#: of the plateau across both runs is the more stable choice than either peak.
#:
#: Cost: 4 extra heads x 3 seeds per fit, i.e. about 1.33x the training time.
BETA = 0.7


def fit_multitask(X, Y, params=None, weights=None):
    """Fit the mean head and the three deviation heads.

    `Y` is the (n, 3) log2 matrix with NaN where unmeasured. The mean head is
    fitted on `nanmean(Y, axis=1)` -- finite for every row, since every row has
    at least one measurement -- and each deviation head on `Y[:, i] - rowmean`,
    which keeps the per-cell masking of `fit_cell` for free.

    Note on the weights: `fit_cell` upweights rows whose *target* is positive,
    so for a deviation head that means "above this sequence's own mean", not
    "active". That is a weighting heuristic rather than a principled choice,
    but it is the one the beta curve above was measured with, so it stays.
    """
    weights = ACTIVE_WEIGHTS if weights is None else weights
    with np.errstate(invalid="ignore"):
        rowmean = np.nanmean(Y, axis=1)
    heads = {"mean": fit_cell(X, rowmean, params=params, weight_active=1.0)}
    for i, c in enumerate(CELLS):
        heads[c] = fit_cell(X, Y[:, i] - rowmean, params=params,
                            weight_active=weights[c])
    return heads


def predict_multitask(heads, X) -> np.ndarray:
    """(n, 3) predicted log2 from the mean/delta heads: mean_hat + delta_hat."""
    m = predict_cell(heads["mean"], X)
    return np.column_stack([m + predict_cell(heads[c], X) for c in CELLS])


def fit_blend(X, Y, params=None, weights=None) -> dict:
    """Both sets of heads, as one bundle for `predict_blend`."""
    weights = ACTIVE_WEIGHTS if weights is None else weights
    base = {c: fit_cell(X, Y[:, i], params=params, weight_active=weights[c])
            for i, c in enumerate(CELLS)}
    return {"base": base, "mt": fit_multitask(X, Y, params=params, weights=weights)}


def predict_blend(bundle, X, beta: float = BETA) -> np.ndarray:
    """Blend the two sets of heads in log2 space with one shared weight."""
    return beta * predict_all(bundle["base"], X) + (1.0 - beta) * predict_multitask(
        bundle["mt"], X)


# ---------------------------------------------------------------------------
# the linear stacker on top of both head sets
# ---------------------------------------------------------------------------

#: How much of the stacker to use: `lam * stacked + (1 - lam) * blend`.
#:
#: What the stacker is. Every head above is fitted on one cell type (or on one
#: contrast) alone, and `BETA` then mixes the two sets with one number shared
#: by all three. The stacker replaces that one number with a small linear model
#: per cell type, fitted on the six out-of-fold columns -- the three per-cell
#: predictions and the three mean/delta ones -- so each cell type learns its
#: own mix *and* how much to borrow from the other two cell types.
#:
#: This subsumes two things we tried separately. The gamma reshaping of step 1
#: is the slice `W = gamma*I + (1-gamma)/3 * J`, and a prediction chain is a
#: particular sparse `W`; fitting `W` gives every chain order at once.
#:
#: Measured on the committed folds, `W` fitted nested (for each fold, from the
#: other four only) so the score stays honest:
#:
#:   lam     0.0    0.2    0.4    0.5    0.6    0.7    0.8    1.0
#:   total 38.66  38.92  39.07  39.13  39.15  39.15  39.12  39.05
#:
#: Monotone up to a flat plateau at 0.5-0.8; every lam > 0 beats lam = 0.
#: 0.6 is the middle of that plateau. Two checks that it is real:
#:
#: * Refitting `W` on *shuffled* labels collapses the total to 36.37, well
#:   below the 38.66 reference. A leak would have kept it high.
#: * Per fold the gain is +1.24, +0.37, +0.04, +1.03, -0.51 (mean +0.44). One
#:   fold is negative, which is why lam stays at 0.6 rather than at the peak.
#:
#: This is the first change where S2 and S4 rise *together* (6.77 -> 7.14 and
#: 16.80 -> 16.92). Everything before it traded one for the other.
#:
#: The caveat to keep in mind: `W` is fitted on out-of-fold predictions, but at
#: inference the heads have seen all the data and are sharper than their OOF
#: selves. That mismatch is why we hold lam below the measured optimum.
STACK_LAM = 0.6

#: Ridge penalty for the stacker fit. The score is flat in it (0, 1 and 10 all
#: land within 0.01), so this is insurance against a degenerate fold, not a
#: tuned parameter.
STACK_RIDGE = 1.0


def stack_inputs(z_base: np.ndarray, z_mt: np.ndarray) -> np.ndarray:
    """(n, 6) design matrix for the stacker: per-cell heads, then mean/delta."""
    return np.hstack([z_base, z_mt])


def fit_stacker(Z: np.ndarray, Y: np.ndarray, weights=None, ridge: float = None) -> dict:
    """Least squares per cell type of measured log2 on `Z`, with an intercept.

    Rows are masked per cell type, exactly as the heads are, and the actives
    carry `ACTIVE_WEIGHTS` -- the same alignment with the scoring that the
    heads use, and it matters here: unweighted, the stacker gains +0.05 instead
    of +0.46.
    """
    weights = ACTIVE_WEIGHTS if weights is None else weights
    ridge = STACK_RIDGE if ridge is None else ridge
    out = {}
    for ci, c in enumerate(CELLS):
        m = np.isfinite(Y[:, ci])
        A, y = Z[m], Y[m, ci]
        sw = np.sqrt(np.where(y > 0, weights[c], 1.0))[:, None]
        A, y = A * sw, y * sw.ravel()
        A = np.column_stack([A, np.ones(len(A))])
        if ridge > 0:
            n = A.shape[1]
            A = np.vstack([A, np.sqrt(ridge) * np.eye(n)])
            y = np.concatenate([y, np.zeros(n)])
        out[c] = np.linalg.lstsq(A, y, rcond=None)[0]
    return out


def apply_stacker(stack: dict, Z: np.ndarray, blend: np.ndarray,
                  lam: float = None) -> np.ndarray:
    """`lam * (Z @ W + intercept) + (1 - lam) * blend`, column order = CELLS."""
    lam = STACK_LAM if lam is None else lam
    pred = np.column_stack([Z @ stack[c][:-1] + stack[c][-1] for c in CELLS])
    return lam * pred + (1.0 - lam) * blend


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
