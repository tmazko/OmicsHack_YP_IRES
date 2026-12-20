"""Bonus task — a hepatocyte-only model, and its submission.

    python -m src.bonus_hepa                      # cross-validate and report
    python -m src.bonus_hepa --predict bench.csv Submission/bonus.csv

Why this file exists at all, when the main submission already has a `rel_hepa`
column. `BonusTaskDescription.md` forbids using `rel_mtubes` and `rel_tcell` as
training labels for the bonus model. The main pipeline's hepatocyte column does
use them, in two places that are easy to miss:

  * `models.fit_multitask` fits its mean head on `nanmean(Y, axis=1)` — the row
    mean over all three cell types, so both forbidden columns are in the label;
  * `models.fit_stacker` targets `rel_hepa` for the hepatocyte row, but its
    inputs include the myotube and T-cell heads, which were fitted on them.
  * `models.calibrate` fits one slope shared across all three cell types.

So the main column is a valid *fallback* — the organisers say outright they
will score it if no specialised model is submitted — but it is not a valid
*specialised model*. This module is the clean version: one head, hepatocyte
labels only, nothing else in the graph.

What it gives up, and why that is expected: the mean/delta heads and the
stacker are what let hepatocytes borrow strength from the other two cell types,
and they measurably helped hepatocytes. Removing them should cost points. The
comparison is printed by `main` so the choice is made on numbers.

Scoring here is the bonus scale — 3 points each for AUPRC, rank and magnitude,
9 in total — not the main task's 7/6/5. There is no block 4: it does not apply
to a single cell type.
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from . import cv, data, models, paths, scoring, submission
from .features import build

CELL = "hepa"
#: Feature sets of the main model, reused verbatim.
SETS = ("kmer", "positional", "structure")
#: Hepatocyte actives are 56 % of the set, so they are not upweighted. See the
#: measurement in `models.ACTIVE_WEIGHTS`: weighting hepa costs it AUPRC.
WEIGHT_ACTIVE = 1.0


def bonus_score(y: np.ndarray, yh: np.ndarray, local_s3_correction: bool = True) -> dict:
    """The three bonus blocks on one cell type, 3 points each.

    `y` is measured log2 (NaN where unmeasured), `yh` predicted log2. The
    block-3 correction is the same one as `scoring.score`, and for the same
    reason: `R_HI` was measured on the benchmark actives, which are tighter
    than the training actives, so an uncorrected training RMSE reads zero.
    """
    meas = np.isfinite(y)
    a = (y[meas] > 0).astype(int)
    pi = float(a.mean())
    auprc = float(average_precision_score(a, yh[meas]))
    b1 = 3 * scoring.clip01((auprc - pi) / (1 - pi))

    act = meas & (y > 0)
    rho = float(spearmanr(yh[act], y[act]).statistic)
    b2 = 3 * scoring.clip01(rho)

    rmse = float(np.sqrt(np.mean((yh[act] - y[act]) ** 2)))
    rhi_local = float(np.sqrt(np.mean((y[act] - scoring.KAPPA[CELL]) ** 2)))
    rmse_scaled = rmse * (scoring.R_HI[CELL] / rhi_local) if local_s3_correction else rmse
    b3 = 3 * scoring.clip01(
        (scoring.R_HI[CELL] - rmse_scaled) / (scoring.R_HI[CELL] - scoring.R_LO))

    return dict(pi=pi, auprc=auprc, rho=rho, rmse=rmse, rmse_scaled=rmse_scaled,
                b1=b1, b2=b2, b3=b3, total=b1 + b2 + b3)


def calibrate(z: np.ndarray, y: np.ndarray, local_s3_correction: bool = True):
    """Affine map `a * z + b` maximising block 3, fitted on hepatocytes alone.

    The main model may not do this — a per-cell slope reorders block 4's pair
    differences. The bonus has no block 4, so the slope is free here. In
    practice it lands close to the shared one anyway (`docs/RESULTS.md`).
    """
    act = np.isfinite(y) & (y > 0)
    ratio = 1.0
    if local_s3_correction:
        rhi_local = float(np.sqrt(np.mean((y[act] - scoring.KAPPA[CELL]) ** 2)))
        ratio = scoring.R_HI[CELL] / rhi_local

    def offset(a):
        return float((y[act] - a * z[act]).mean())

    def b3(a, b):
        rmse = np.sqrt(np.mean((a * z[act] + b - y[act]) ** 2)) * ratio
        return scoring.clip01(
            (scoring.R_HI[CELL] - rmse) / (scoring.R_HI[CELL] - scoring.R_LO))

    best = (-1.0, 1.0, offset(1.0))
    for a in np.linspace(0.02, 2.0, 400):
        b = offset(a)
        v = b3(a, b)
        if v > best[0]:
            best = (v, a, b)
    return best[1], best[2]


def cross_validate(df: pd.DataFrame, X: pd.DataFrame) -> np.ndarray:
    """Out-of-fold predicted log2 hepatocyte activity, on the committed folds.

    `fit_cell` masks the 88 rows without a hepatocyte reading by itself, so the
    head trains on 1,598 rows and never sees an imputed label.
    """
    Xv = X.to_numpy(np.float32)
    y = df[f"log2_{CELL}"].to_numpy(float)
    oof = np.full(len(df), np.nan)
    for tr, va in cv.split(df):
        head = models.fit_cell(Xv[tr], y[tr], weight_active=WEIGHT_ACTIVE)
        oof[va] = models.predict_cell(head, Xv[va])
    return oof


def general_hepa_oof(df: pd.DataFrame, X: pd.DataFrame = None) -> np.ndarray:
    """The main pipeline's hepatocyte column, out-of-fold — the fallback.

    Reuses the cached `oof_beta.npz` when it is there, so the comparison does
    not cost a second full cross-validation. Returns NaN if the cache is
    missing and `X` was not supplied to recompute it.
    """
    from . import train

    cache = paths.ARTIFACTS / "oof_beta.npz"
    if cache.exists():
        d = np.load(cache)
        oof_base, oof_mt, Y = d["base"], d["mt"], d["Y"]
    elif X is not None:
        oof_base, oof_mt, Y = train.cross_validate(df, X)
    else:
        return None

    z = train.nested_stack_oof(df, oof_base, oof_mt, Y)
    a, b = models.calibrate(z, Y)
    return models.apply_calibration(z, a, b), Y


def fit_final(df: pd.DataFrame, X: pd.DataFrame, a: float, b: float) -> dict:
    """Fit the head on every hepatocyte-measured row and bundle it."""
    head = models.fit_cell(X.to_numpy(np.float32), df[f"log2_{CELL}"].to_numpy(float),
                           weight_active=WEIGHT_ACTIVE)
    return dict(head=head, cal=(a, b), sets=list(SETS), columns=list(X.columns))


def predict(bundle: dict, in_csv, out_csv):
    """Benchmark CSV in, `guid,sequence,rel_hepa` out."""
    d = data.load_inference_csv(in_csv)
    X = build(d, bundle["sets"])
    if list(X.columns) != bundle["columns"]:
        raise ValueError("feature columns differ from the ones the model was trained on")
    a, b = bundle["cal"]
    z = a * models.predict_cell(bundle["head"], X.to_numpy(np.float32)) + b
    out = pd.DataFrame({"guid": d.guid.to_numpy(), "sequence": d.sequence.to_numpy(),
                        f"rel_{CELL}": np.clip(2.0 ** z, 1e-9, None)})
    if not np.isfinite(out[f"rel_{CELL}"]).all() or not (out[f"rel_{CELL}"] > 0).all():
        raise ValueError("predictions must be finite and strictly positive")
    out.to_csv(out_csv, index=False)
    print(f"wrote {out_csv} — {len(out)} rows")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predict", nargs=2, metavar=("IN_CSV", "OUT_CSV"), default=None)
    args = p.parse_args()

    df = data.load_train()
    X = build(df, list(SETS))
    y = df[f"log2_{CELL}"].to_numpy(float)
    print(f"{len(df)} rows, {np.isfinite(y).sum()} with a hepatocyte reading, "
          f"{X.shape[1]} features")

    z = cross_validate(df, X)
    a, b = calibrate(z, y)
    spec = bonus_score(y, a * z + b)

    print("\nspecialised, hepatocyte labels only (out-of-fold):")
    print(f"  slope {a:.3f}  offset {b:.3f}")
    print(f"  AUPRC {spec['auprc']:.3f} (pi {spec['pi']:.3f})  rho {spec['rho']:+.3f}  "
          f"RMSE {spec['rmse_scaled']:.3f}")
    print(f"  b1={spec['b1']:.2f}  b2={spec['b2']:.2f}  b3={spec['b3']:.2f}  "
          f"-> {spec['total']:.2f}/9")

    gen = general_hepa_oof(df, X)
    if gen is not None:
        zg, Y = gen
        full = scoring.score(
            df, submission.to_submission(df.guid, df.sequence, zg),
            local_s3_correction=True)
        gs = bonus_score(Y[:, data.CELLS.index(CELL)], zg[:, data.CELLS.index(CELL)])
        print(f"\ngeneral model's hepatocyte column (the fallback; "
              f"main-task total {full['total']:.2f}/75):")
        print(f"  AUPRC {gs['auprc']:.3f}  rho {gs['rho']:+.3f}  "
              f"RMSE {gs['rmse_scaled']:.3f}")
        print(f"  b1={gs['b1']:.2f}  b2={gs['b2']:.2f}  b3={gs['b3']:.2f}  "
              f"-> {gs['total']:.2f}/9")
        print(f"\nspecialised - fallback = {spec['total'] - gs['total']:+.2f} points")

    if args.predict:
        predict(fit_final(df, X, a, b), *args.predict)


if __name__ == "__main__":
    main()
