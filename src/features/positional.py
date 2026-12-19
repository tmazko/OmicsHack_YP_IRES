"""Positional composition — the same counting the k-mer set does, but by region.

The EDA found that *where* the composition sits matters more than the overall
number: GC of the middle third reaches Spearman +0.53 against activity in
myotubes, where whole-sequence GC only reaches +0.41, and the 3'-vs-5' GC skew
flips sign for hepatocytes (-0.40 / -0.37 for myotubes and T cells, +0.15 for
hepatocytes). A single number per sequence throws that away.

So: every statistic is computed per segment (thirds and fifths) and per anchored
window (first 100 nt, last 100 nt, last 50 nt). Lengths run 300-1000 nt, so
everything is a fraction or a per-length ratio and nothing scales with length,
except `pos_length` itself, which is kept deliberately — it was the one cheap
feature with any signal among the actives.

Reads only `sequence`, as the feature contract requires.
"""

import itertools

import numpy as np
import pandas as pd

ALPHABET = "ACGT"
DINUCS = ["".join(p) for p in itertools.product(ALPHABET, repeat=2)]
TRINUCS = ["".join(p) for p in itertools.product(ALPHABET, repeat=3)]

#: Segment schemes: thirds for the coarse view, fifths for the finer one.
N_SEGMENTS = (3, 5)
#: Anchored windows, as (name, slice). The 3' end carries the start codon.
WINDOWS = {"first100": slice(0, 100), "last100": slice(-100, None), "last50": slice(-50, None)}
PYRIMIDINES = set("CT")


def _segments(seq: str, n: int):
    edges = np.linspace(0, len(seq), n + 1).astype(int)
    return [seq[edges[i]:edges[i + 1]] for i in range(n)]


def _skews(s: str) -> dict:
    """GC content plus the two strand skews, each guarded against an empty base pair."""
    if not s:
        return {"gc": 0.0, "gc_skew": 0.0, "at_skew": 0.0}
    a, c, g, t = (s.count(b) for b in ALPHABET)
    gc, at = g + c, a + t
    return {"gc": gc / len(s),
            "gc_skew": (g - c) / gc if gc else 0.0,
            "at_skew": (a - t) / at if at else 0.0}


def _mono(s: str) -> dict:
    n = max(len(s), 1)
    return {b: s.count(b) / n for b in ALPHABET}


def _ngram(s: str, grams: list, k: int) -> dict:
    counts = dict.fromkeys(grams, 0)
    for i in range(len(s) - k + 1):
        g = s[i:i + k]
        if g in counts:
            counts[g] += 1
    total = max(sum(counts.values()), 1)
    return {g: v / total for g, v in counts.items()}


def _pyrimidine_tract(s: str) -> tuple:
    """(length of the longest C/T run, midpoint of that run as a fraction of length).

    The position is relative so it stays comparable across 300-1000 nt.
    """
    best_len, best_start, run_len, run_start = 0, 0, 0, 0
    for i, ch in enumerate(s):
        if ch in PYRIMIDINES:
            if run_len == 0:
                run_start = i
            run_len += 1
            if run_len > best_len:
                best_len, best_start = run_len, run_start
        else:
            run_len = 0
    if not best_len:
        return 0, 0.0
    return best_len, (best_start + best_len / 2) / len(s)


def _features(seq: str) -> dict:
    s = seq.upper()
    n = len(s)
    f = {"length": float(n)}

    # thirds and fifths: skews, then mononucleotide composition
    for n_seg in N_SEGMENTS:
        for i, part in enumerate(_segments(s, n_seg)):
            for k, v in _skews(part).items():
                f[f"s{n_seg}_{i}_{k}"] = v
            for b, v in _mono(part).items():
                f[f"s{n_seg}_{i}_frac{b}"] = v

    # dinucleotide composition, thirds only — fifths would be 80 more columns
    # for the same information at a noisier resolution
    for i, part in enumerate(_segments(s, 3)):
        for g, v in _ngram(part, DINUCS, 2).items():
            f[f"s3_{i}_di{g}"] = v

    # 3-mers for the two ends only: the 5' end recruits, the 3' end carries the AUG
    thirds = _segments(s, 3)
    for name, part in (("5p", thirds[0]), ("3p", thirds[2])):
        for g, v in _ngram(part, TRINUCS, 3).items():
            f[f"tri_{name}_{g}"] = v

    # anchored windows
    for name, win in WINDOWS.items():
        part = s[win]
        for k, v in _skews(part).items():
            f[f"w_{name}_{k}"] = v
        for b, v in _mono(part).items():
            f[f"w_{name}_frac{b}"] = v

    # contrasts between regions — these are what carry the cell-type signal
    f["gc_skew_3p_5p"] = f["s3_2_gc"] - f["s3_0_gc"]
    f["gc_mid_minus_ends"] = f["s3_1_gc"] - (f["s3_0_gc"] + f["s3_2_gc"]) / 2

    # polypyrimidine tract: length normalised, and where it sits
    tract_len, tract_pos = _pyrimidine_tract(s)
    f["pyr_tract_len"] = float(tract_len)
    f["pyr_tract_len_rel"] = tract_len / n
    f["pyr_tract_pos_rel"] = tract_pos
    f["pyr_frac"] = sum(ch in PYRIMIDINES for ch in s) / n

    return f


def add(df: pd.DataFrame) -> pd.DataFrame:
    """(df) -> DataFrame of positional composition features, indexed like `df`."""
    rows = [_features(s) for s in df["sequence"].to_numpy()]
    out = pd.DataFrame(rows, index=df.index).astype(np.float32)
    out.columns = [f"pos_{c}" for c in out.columns]
    return out
