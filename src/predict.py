"""Inference: submission-formatted CSV without predictions in, complete one out.

    python -m src.predict benchmark.csv submission_DetransformedLatte.csv

The input needs `guid` and `sequence`; any `rel_*` columns it happens to carry
are ignored and overwritten. This is the exact path the benchmark will take, so
run it as a smoke test before the deadline rather than at it.
"""

import argparse

import joblib
import numpy as np

from . import data, models, paths, submission
from .features import build


def predict(in_csv, out_csv, model_path=None):
    model_path = model_path or paths.MODEL_PATH
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} not found — run `python -m src.train` first")

    bundle = joblib.load(model_path)
    d = data.load_inference_csv(in_csv)
    X = build(d, bundle["sets"])

    if list(X.columns) != bundle["columns"]:
        raise ValueError("feature columns differ from the ones the model was trained on")

    Xv = X.to_numpy(np.float32)
    beta = bundle.get("beta", models.BETA)
    z_base = models.predict_all(bundle["models"]["base"], Xv)
    z_mt = models.predict_multitask(bundle["models"]["mt"], Xv)
    blend = beta * z_base + (1.0 - beta) * z_mt
    if bundle.get("stack") is None:
        z = blend
    else:
        z = models.apply_stacker(bundle["stack"], models.stack_inputs(z_base, z_mt),
                                 blend, lam=bundle.get("lam", models.STACK_LAM))
    a, b = bundle["cal"]
    sub = submission.to_submission(d.guid, d.sequence, models.apply_calibration(z, a, b))
    submission.validate(sub).to_csv(out_csv, index=False)
    print(f"wrote {out_csv} — {len(sub)} rows")
    return sub


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("in_csv")
    p.add_argument("out_csv")
    p.add_argument("--model", default=None)
    args = p.parse_args()
    predict(args.in_csv, args.out_csv, model_path=args.model)


if __name__ == "__main__":
    main()
