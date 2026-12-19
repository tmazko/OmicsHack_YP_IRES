"""Cross-validate on the committed folds, then fit on everything and save.

    python -m src.train                          # baseline: kmer features
    python -m src.train --sets kmer structure    # once structure.py exists
    python -m src.train --name my-experiment     # label the results.csv row

Always reports the score with the local block-3 correction on (see
`scoring.score`), because these are CV predictions on the training set.
"""

import argparse
import csv
import datetime as dt
import getpass

import joblib
import numpy as np

from . import cv, data, models, paths, scoring, submission
from .data import CELLS
from .features import build

RESULTS_COLUMNS = ["date", "who", "branch", "feature_set", "model",
                   "S1", "S2", "S3", "S4", "total"]


def cross_validate(df, X, params=None, weights=None):
    """Out-of-fold predicted log2 from both head sets, kept separate.

    Returns `(oof_base, oof_mt, Y)`. They are returned unblended because the
    stacker is fitted on all six columns; `models.BETA` combines them only as
    the fallback that `models.STACK_LAM` mixes back in.
    """
    weights = models.ACTIVE_WEIGHTS if weights is None else weights
    Y = data.targets(df)
    Xv = X.to_numpy(np.float32)
    oof_base, oof_mt = np.full_like(Y, np.nan), np.full_like(Y, np.nan)
    for tr, va in cv.split(df):
        bundle = models.fit_blend(Xv[tr], Y[tr], params=params, weights=weights)
        oof_base[va] = models.predict_all(bundle["base"], Xv[va])
        oof_mt[va] = models.predict_multitask(bundle["mt"], Xv[va])
    return oof_base, oof_mt, Y


def nested_stack_oof(df, oof_base, oof_mt, Y, beta=None, lam=None, weights=None):
    """Honest out-of-fold prediction of the stacker.

    For each committed fold, `W` is fitted on the other four folds only and
    applied to the held-out one, so no fold's labels ever reach the `W` that
    scores it. Fitting `W` on the same rows it is scored on would be plainly
    optimistic -- seven free coefficients per cell type.
    """
    beta = models.BETA if beta is None else beta
    lam = models.STACK_LAM if lam is None else lam
    Z = models.stack_inputs(oof_base, oof_mt)
    blend = beta * oof_base + (1.0 - beta) * oof_mt
    out = np.empty_like(blend)
    for tr, va in cv.split(df):
        stack = models.fit_stacker(Z[tr], Y[tr], weights=weights)
        out[va] = models.apply_stacker(stack, Z[va], blend[va], lam=lam)
    return out


def append_result(row: dict, path=None) -> None:
    """Append one line to experiments/results.csv. Never rewrites what is there."""
    path = path or paths.RESULTS_CSV
    paths.ensure_dirs()
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=RESULTS_COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)


def run(sets=("kmer",), name="baseline", model_name="lgbm-per-cell",
        who=None, params=None, save=True, log=True, weights=None, beta=None,
        lam=None):
    weights = models.ACTIVE_WEIGHTS if weights is None else weights
    beta = models.BETA if beta is None else beta
    lam = models.STACK_LAM if lam is None else lam
    df = data.load_train()
    X = build(df, list(sets))
    print(f"{len(df)} rows, {X.shape[1]} features, sets={list(sets)}")
    print(f"active weights: {weights}  beta: {beta}  stack lam: {lam}")

    oof_base, oof_mt, Y = cross_validate(df, X, params=params, weights=weights)
    oof = nested_stack_oof(df, oof_base, oof_mt, Y, beta=beta, lam=lam, weights=weights)
    a, b = models.calibrate(oof, Y)
    print(f"calibration: slope={a:.3f} offsets={np.round(b, 3).tolist()}")

    sub = submission.to_submission(df.guid, df.sequence,
                                   models.apply_calibration(oof, a, b))
    r = scoring.score(df, submission.validate(sub), local_s3_correction=True)
    print(scoring.format_report(r))

    if save:
        fitted = models.fit_blend(X.to_numpy(np.float32), Y, params=params,
                                  weights=weights)
        # The stacker ships fitted on the *full* out-of-fold matrix: it is the
        # one part of the model that must never see a head's in-sample output.
        stack = models.fit_stacker(models.stack_inputs(oof_base, oof_mt), Y,
                                   weights=weights)
        paths.ensure_dirs()
        joblib.dump({"models": fitted, "cal": (a, b), "sets": list(sets),
                     "beta": beta, "stack": stack, "lam": lam,
                     "columns": list(X.columns)}, paths.MODEL_PATH)
        print(f"saved {paths.MODEL_PATH}")

    if log:
        append_result({
            "date": dt.date.today().isoformat(),
            "who": who or getpass.getuser(),
            "branch": name,
            "feature_set": "+".join(sets),
            "model": model_name,
            **{k: round(float(r[k]), 2) for k in ["S1", "S2", "S3", "S4", "total"]},
        })
        print(f"logged to {paths.RESULTS_CSV}")

    return r, df, oof, (a, b)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sets", nargs="+", default=["kmer"], help="feature sets to build")
    p.add_argument("--name", default="baseline", help="experiment name for results.csv")
    p.add_argument("--model", default="lgbm-per-cell")
    p.add_argument("--who", default=None)
    p.add_argument("--no-save", action="store_true", help="do not write model.joblib")
    p.add_argument("--no-log", action="store_true", help="do not append to results.csv")
    p.add_argument("--beta", type=float, default=None,
                   help="blend weight of the per-cell heads; 1.0 disables the "
                        "mean/delta heads. Default models.BETA")
    p.add_argument("--lam", type=float, default=None,
                   help="how much of the linear stacker to use; 0.0 disables it. "
                        "Default models.STACK_LAM")
    args = p.parse_args()
    run(sets=args.sets, name=args.name, model_name=args.model, who=args.who,
        save=not args.no_save, log=not args.no_log, beta=args.beta, lam=args.lam)


if __name__ == "__main__":
    main()
