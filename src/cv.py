"""Cross-validation folds — grouped by identity cluster, written down once.

Two rules, both non-negotiable (see CLAUDE.md):

1. **Grouped by `cluster`, never a plain KFold.** The 1686 sequences fall into
   only 1522 identity clusters; 76 clusters hold more than one member (the
   largest hold 17 and 13), and in 55 of those 76 every member carries the same
   `active_hepa` label. A plain KFold puts near-duplicates on both sides of the
   split, which inflates CV and makes you pick the overfitted model. The
   organisers' README says to use `cluster` for grouped splits, which also tells
   us the benchmark was held out the same way.

2. **Folds are read from `experiments/folds.csv`, not recomputed.** Four people
   comparing scores on four different splits compare nothing. The file is
   generated once, committed, and from then on it is the single source of truth.
   If it is ever regenerated, every number in `experiments/results.csv` before
   that point becomes incomparable — so don't.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from . import paths

N_SPLITS = 5
SEED = 0


def make_folds(df: pd.DataFrame, n_splits: int = N_SPLITS) -> pd.DataFrame:
    """Build the guid -> fold assignment. Call this once, ever."""
    fold = np.empty(len(df), dtype=int)
    splitter = GroupKFold(n_splits=n_splits)
    for k, (_, va) in enumerate(splitter.split(df, groups=df["cluster"])):
        fold[va] = k
    return pd.DataFrame({"guid": df["guid"].to_numpy(), "fold": fold})


def write_folds(df: pd.DataFrame, path=None, n_splits: int = N_SPLITS) -> pd.DataFrame:
    """Generate and persist the folds. Refuses to overwrite an existing file."""
    path = path or paths.FOLDS_CSV
    if path.exists():
        raise FileExistsError(
            f"{path} already exists. Regenerating folds invalidates every score "
            "recorded so far — delete it by hand if you really mean to."
        )
    paths.ensure_dirs()
    folds = make_folds(df, n_splits=n_splits)
    folds.to_csv(path, index=False)
    return folds


def load_folds(df: pd.DataFrame, path=None) -> np.ndarray:
    """Fold index per row of `df`, in `df`'s own row order.

    Raises if any guid is unknown to the fold file, which is how you find out
    that you are validating on rows the committed split never saw.
    """
    path = path or paths.FOLDS_CSV
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Generate it once with `python -m src.cv` and commit it."
        )
    folds = pd.read_csv(path)
    mapping = dict(zip(folds["guid"], folds["fold"]))
    unknown = set(df["guid"]) - set(mapping)
    if unknown:
        raise KeyError(
            f"{len(unknown)} guid(s) are not in {path.name}, e.g. {sorted(unknown)[:3]}"
        )
    return df["guid"].map(mapping).to_numpy(int)


def split(df: pd.DataFrame, path=None):
    """Yield (train_idx, val_idx) positional index arrays, fold by fold."""
    fold = load_folds(df, path=path)
    for k in range(fold.max() + 1):
        va = np.flatnonzero(fold == k)
        tr = np.flatnonzero(fold != k)
        yield tr, va


if __name__ == "__main__":
    from . import data

    df = data.load_train()
    folds = write_folds(df)
    sizes = folds["fold"].value_counts().sort_index()
    print(f"wrote {paths.FOLDS_CSV} — {len(folds)} rows, fold sizes: {list(sizes)}")
