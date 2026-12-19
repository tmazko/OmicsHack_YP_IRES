"""5-mer composition + length + GC — the original baseline feature set.

Carried over verbatim from `notebooks/0_baseline_original.ipynb`. Do not
"improve" it: it is the fixed reference every other feature set is compared
against. New ideas go in a new module.

Everything here is computable from the sequence alone, because the benchmark
hands us `guid` and `sequence` and nothing else.
"""

import itertools

import numpy as np
import pandas as pd

K = 5
KMERS = ["".join(p) for p in itertools.product("ACGT", repeat=K)]
KIDX = {k: i for i, k in enumerate(KMERS)}
COLUMNS = [f"kmer_{k}" for k in KMERS] + ["seq_length", "seq_gc"]


def _matrix(seqs) -> np.ndarray:
    X = np.zeros((len(seqs), len(KMERS) + 2), np.float32)
    for r, s in enumerate(seqs):
        s = s.upper()
        for j in range(len(s) - K + 1):
            i = KIDX.get(s[j:j + K])
            if i is not None:
                X[r, i] += 1
        X[r, :-2] /= max(X[r, :-2].sum(), 1)
        X[r, -2] = len(s)
        X[r, -1] = (s.count("G") + s.count("C")) / len(s)
    return X


def add(df: pd.DataFrame) -> pd.DataFrame:
    """(df) -> DataFrame of new feature columns, indexed like `df`."""
    return pd.DataFrame(_matrix(df["sequence"].to_numpy()),
                        columns=COLUMNS, index=df.index)
