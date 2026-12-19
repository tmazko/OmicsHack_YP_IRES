"""Turning predicted log2 values into a valid submission.

The scoring harness takes log2 of every submitted value, so predictions must be
finite and strictly positive. The clip is not optional.
"""

import numpy as np
import pandas as pd

from .data import CELLS

#: Floor for submitted ratios. Anything at or below zero breaks the scorer.
MIN_RATIO = 1e-9


def to_submission(guid, sequence, z: np.ndarray) -> pd.DataFrame:
    """guid, sequence and predicted log2 (n, 3) -> submission-formatted frame."""
    z = np.asarray(z, float)
    if z.shape[1] != len(CELLS):
        raise ValueError(f"expected {len(CELLS)} columns of log2 predictions, got {z.shape[1]}")

    out = pd.DataFrame({"guid": np.asarray(guid), "sequence": np.asarray(sequence)})
    for i, c in enumerate(CELLS):
        out[f"rel_{c}"] = np.clip(2.0 ** z[:, i], MIN_RATIO, None)
    return out


def validate(sub: pd.DataFrame) -> pd.DataFrame:
    """Raise unless `sub` is a submission the scorer will accept."""
    expected = ["guid", "sequence"] + [f"rel_{c}" for c in CELLS]
    if list(sub.columns) != expected:
        raise ValueError(f"columns must be exactly {expected}, got {list(sub.columns)}")
    v = sub[[f"rel_{c}" for c in CELLS]].to_numpy(float)
    if not np.isfinite(v).all():
        raise ValueError("submission contains non-finite predictions")
    if not (v > 0).all():
        raise ValueError("submission contains predictions that are not strictly positive")
    if sub["guid"].duplicated().any():
        raise ValueError("submission contains duplicate guids")
    return sub
