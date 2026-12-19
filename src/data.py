"""Loading the MPRA training set, and the per-cell-type missingness masks.

The one thing that matters here: **missingness is per cell type, and it is not
random.** 88 of the 1686 sequences have no `hepa` measurement, and 86 of those
88 are Picornaviridae with a 61 % active rate in mtubes against a 12.3 % base
rate. They are a separate enriched sub-library, not random dropout.

So: never impute them, and never drop the whole row. Mask per cell type —
train the mtubes and tcell heads on all 1686 rows and the hepa head on the 1598
that have a hepa label.
"""

import numpy as np
import pandas as pd

from . import paths

CELLS = ["mtubes", "tcell", "hepa"]
PAIRS = [("mtubes", "tcell"), ("mtubes", "hepa"), ("tcell", "hepa")]

#: Columns that exist in training but NOT at inference time. The benchmark CSV
#: carries `guid` and `sequence` and nothing else, so anything listed here is
#: forbidden as a model feature. See CLAUDE.md.
TRAIN_ONLY_COLUMNS = [
    "length", "cluster",
    "rel_mtubes", "rel_tcell", "rel_hepa",
    "log2_mtubes", "log2_tcell", "log2_hepa",
    "active_mtubes", "active_tcell", "active_hepa",
    "n_celltypes_active", "n_celltypes_measured",
    "organism", "approx_organism", "family", "taxonomy",
]


def load_train(path=None) -> pd.DataFrame:
    """Read the MPRA training TSV as-is. 1686 rows x 19 columns."""
    df = pd.read_csv(path or paths.TRAIN_TSV, sep="\t")
    expected = {"guid", "sequence", "cluster"} | {f"log2_{c}" for c in CELLS}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"training file is missing columns: {sorted(missing)}")
    return df


def targets(df: pd.DataFrame) -> np.ndarray:
    """(n, 3) matrix of log2 activity, column order = CELLS. NaN where unmeasured."""
    return np.column_stack([df[f"log2_{c}"].to_numpy(float) for c in CELLS])


def measured_mask(df: pd.DataFrame) -> np.ndarray:
    """(n, 3) boolean: True where that cell type was measured for that sequence."""
    return np.isfinite(targets(df))


def active_mask(df: pd.DataFrame) -> np.ndarray:
    """(n, 3) boolean: True where measured AND log2 > 0 (a true active)."""
    y = targets(df)
    return np.isfinite(y) & (y > 0)


def pi(df: pd.DataFrame) -> dict:
    """Active fraction per cell type, over the measured rows of that cell type."""
    y, meas = targets(df), measured_mask(df)
    return {c: float((y[meas[:, i], i] > 0).mean()) for i, c in enumerate(CELLS)}


def kappa(df: pd.DataFrame) -> dict:
    """Mean log2 activity of the training actives, per cell type.

    This is the constant predictor the scoring leaflet calls kappa_c. On the
    full training set it reproduces the leaflet's 0.8518 / 1.0658 / 0.6422,
    which is how we know the benchmark is drawn from the same pool.
    """
    y, act = targets(df), active_mask(df)
    return {c: float(y[act[:, i], i].mean()) for i, c in enumerate(CELLS)}


def load_inference_csv(path) -> pd.DataFrame:
    """Read a submission-formatted CSV that has no predictions yet.

    Only `guid` and `sequence` are required and only they may be used; any
    `rel_*` columns present are ignored and overwritten.
    """
    d = pd.read_csv(path)
    missing = {"guid", "sequence"} - set(d.columns)
    if missing:
        raise ValueError(f"inference CSV is missing columns: {sorted(missing)}")
    d = d.dropna(subset=["guid", "sequence"])
    return d.reset_index(drop=True)
