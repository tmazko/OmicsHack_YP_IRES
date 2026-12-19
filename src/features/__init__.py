"""The feature registry — the one file the whole team shares.

Contract. Every feature module exposes exactly one function:

    def add(df: pd.DataFrame) -> pd.DataFrame

It receives the full dataframe, it may read **only `df["sequence"]`** (and
`guid`, to key a cache), and it returns a DataFrame of new columns indexed like
`df`. It must not read `cluster`, `family`, `organism`, `taxonomy`, `length` or
any `rel_*`/`log2_*`/`active_*` column — none of those exist at inference time,
and using them silently breaks the model on the benchmark while making CV look
better. See CLAUDE.md.

To register a set, add **exactly one line** to `FEATURE_SETS` and one import.
That keeps the merge conflict on this shared file down to a single line.

    from . import kmer, structure
    FEATURE_SETS = {"kmer": kmer.add, "structure": structure.add}

Then everywhere else:

    X = build(df, ["kmer", "structure"])
"""

import pandas as pd

from . import embeddings, external, kmer, positional, structure

#: name -> add(df) -> DataFrame. One line per feature module, nothing else.
FEATURE_SETS = {
    "kmer": kmer.add,
    "positional": positional.add,
    "structure": structure.add,
    "plm": embeddings.add,
    "external": external.add,
}


def build(df: pd.DataFrame, sets) -> pd.DataFrame:
    """Concatenate the named feature sets into one matrix, in the order given."""
    if isinstance(sets, str):
        sets = [sets]
    unknown = [s for s in sets if s not in FEATURE_SETS]
    if unknown:
        raise KeyError(f"unknown feature set(s) {unknown}; have {sorted(FEATURE_SETS)}")

    parts = []
    for name in sets:
        part = FEATURE_SETS[name](df)
        if len(part) != len(df):
            raise ValueError(f"feature set {name!r} returned {len(part)} rows for {len(df)}")
        parts.append(part)

    X = pd.concat(parts, axis=1)
    dupes = X.columns[X.columns.duplicated()].tolist()
    if dupes:
        raise ValueError(f"duplicate feature column names across sets: {dupes[:5]}")
    return X
