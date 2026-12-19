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
    """Out-of-fold predicted log2, using the folds from experiments/folds.csv."""
    weights = models.ACTIVE_WEIGHTS if weights is None else weights
    Y = data.targets(df)
    Xv = X.to_numpy(np.float32)
    oof = np.full_like(Y, np.nan)
    for tr, va in cv.split(df):
        for ci, c in enumerate(CELLS):
            head = models.fit_cell(Xv[tr], Y[tr, ci], params=params,
                                   weight_active=weights[c])
            oof[va, ci] = models.predict_cell(head, Xv[va])
    return oof, Y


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
        who=None, params=None, save=True, log=True, weights=None):
    weights = models.ACTIVE_WEIGHTS if weights is None else weights
    df = data.load_train()
    X = build(df, list(sets))
    print(f"{len(df)} rows, {X.shape[1]} features, sets={list(sets)}")
    print(f"active weights: {weights}")

    oof, Y = cross_validate(df, X, params=params, weights=weights)
    a, b = models.calibrate(oof, Y)
    print(f"calibration: slope={a:.3f} offsets={np.round(b, 3).tolist()}")

    sub = submission.to_submission(df.guid, df.sequence,
                                   models.apply_calibration(oof, a, b))
    r = scoring.score(df, submission.validate(sub), local_s3_correction=True)
    print(scoring.format_report(r))

    if save:
        fitted = {c: models.fit_cell(X.to_numpy(np.float32), Y[:, i], params=params,
                                     weight_active=weights[c])
                  for i, c in enumerate(CELLS)}
        paths.ensure_dirs()
        joblib.dump({"models": fitted, "cal": (a, b), "sets": list(sets),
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
    args = p.parse_args()
    run(sets=args.sets, name=args.name, model_name=args.model, who=args.who,
        save=not args.no_save, log=not args.no_log)


if __name__ == "__main__":
    main()
