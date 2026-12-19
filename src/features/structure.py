"""RNA secondary structure — the main bet for blocks 2 and 3.

The EDA was blunt about why this module exists: among true actives, every cheap
compositional feature correlates with activity at about zero, which is why
blocks 2 and 3 score 6.9 of 33. An IRES works by folding, and k-mer frequencies
cannot see a fold. If those 33 points are reachable at all, it is from here.

What is computed, per sequence:

* global fold — MFE, ensemble free energy, ensemble diversity, and the gap
  between the ground state and the ensemble (a well-determined fold has a small
  gap; a floppy one does not);
* fold topology from the MFE structure — stems, hairpins, paired fraction;
* local accessibility from `RNAplfold` at two window sizes, averaged over the
  5' third, the middle, the 3' third, and the anchored end windows;
* the 3'-terminal 150 nt folded on its own — the start codon lives there, and
  local structure around it may matter more than the global fold;
* start-codon geometry — uAUG count, distance from the 3' end to the last AUG,
  its Kozak context, and how accessible it is;
* accessibility of the longest polypyrimidine tract, not just its length.

Cost. The partition function is O(n^3) and lengths run to 1000 nt: about 110
minutes of single-core work for the training set, so this module runs over a
process pool and caches to `experiments/artifacts/structure.parquet`, keyed by
a hash of the sequence rather than by guid, so the cache carries over to the
benchmark sequences. Precompute with:

    python -m src.features.structure

Reads only `sequence`, as the feature contract requires.
"""

import hashlib
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd

from .. import paths

CACHE = paths.ARTIFACTS / "structure.parquet"
PLFOLD_WINDOWS = (40, 80)
PURINES = set("AG")
PYRIMIDINES = set("CT")


def _key(seq: str) -> str:
    return hashlib.sha1(seq.upper().encode()).hexdigest()


def _rna(seq: str) -> str:
    return seq.upper().replace("T", "U")


# --------------------------------------------------------------------------
# the per-sequence computation
# --------------------------------------------------------------------------

def _topology(ss: str) -> dict:
    """Stems, hairpins and paired fraction, read off the MFE dot-bracket."""
    import RNA

    pt = RNA.ptable(ss)
    n = pt[0]
    opens = {i: pt[i] for i in range(1, n + 1) if pt[i] > i}

    stems, seen = [], set()
    for i in sorted(opens):
        if i in seen:
            continue
        a, b, length = i, opens[i], 0
        while a in opens and opens[a] == b:
            seen.add(a)
            length += 1
            a, b = a + 1, b - 1
        stems.append(length)

    loops = [j - i - 1 for i, j in opens.items()
             if all(pt[k] == 0 for k in range(i + 1, j))]

    paired = sum(1 for i in range(1, n + 1) if pt[i] != 0)
    return {
        "paired_frac": paired / n,
        "n_stems": float(len(stems)),
        "stems_per_kb": len(stems) / n * 1000,
        "max_stem": float(max(stems, default=0)),
        "mean_stem": float(np.mean(stems)) if stems else 0.0,
        "n_hairpins": float(len(loops)),
        "hairpins_per_kb": len(loops) / n * 1000,
        "mean_hairpin_loop": float(np.mean(loops)) if loops else 0.0,
        "max_hairpin_loop": float(max(loops, default=0)),
    }


def _unpaired_profile(seq_rna: str, window: int) -> np.ndarray:
    """Per-base probability of being unpaired, from RNAplfold."""
    import RNA

    up = RNA.pfl_fold_up(seq_rna, 1, window, window)
    # up is 1-indexed with a leading placeholder row and column
    return np.array([up[i][1] for i in range(1, len(up))], dtype=float)


def _longest_pyrimidine_tract(s: str) -> tuple:
    best_len, best_start, run, start = 0, 0, 0, 0
    for i, ch in enumerate(s):
        if ch in PYRIMIDINES:
            if run == 0:
                start = i
            run += 1
            if run > best_len:
                best_len, best_start = run, start
        else:
            run = 0
    return best_start, best_len


def _kozak_score(s: str, aug: int) -> float:
    """How well the context around an AUG matches the Kozak consensus gccRccAUGG.

    Two positions carry most of the effect: a purine at -3 and a G at +4.
    Score is 0, 1 or 2.
    """
    score = 0.0
    if aug - 3 >= 0 and s[aug - 3] in PURINES:
        score += 1
    if aug + 3 < len(s) and s[aug + 3] == "G":
        score += 1
    return score


def compute(seq: str) -> dict:
    """Every structural feature for one sequence. Top-level, so it is picklable."""
    import RNA

    s = seq.upper()
    n = len(s)
    r = _rna(s)
    f = {}

    # --- global fold -----------------------------------------------------
    fc = RNA.fold_compound(r)
    ss, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    _, efe = fc.pf()
    diversity = fc.mean_bp_distance()

    f["mfe"] = float(mfe)
    f["mfe_per_nt"] = float(mfe) / n
    f["efe"] = float(efe)
    f["efe_per_nt"] = float(efe) / n
    f["mfe_efe_gap"] = float(mfe - efe)
    f["mfe_efe_gap_per_nt"] = float(mfe - efe) / n
    f["ens_diversity"] = float(diversity)
    f["ens_diversity_per_nt"] = float(diversity) / n
    f.update(_topology(ss))

    # --- 3'-terminal 150 nt, folded on its own ---------------------------
    tail = r[-150:]
    _, mfe_tail = RNA.fold_compound(tail).mfe()
    f["mfe_3p150"] = float(mfe_tail)
    f["mfe_3p150_per_nt"] = float(mfe_tail) / len(tail)
    # local minus global density: is the 3' end tighter than the average?
    f["mfe_3p150_vs_global"] = f["mfe_3p150_per_nt"] - f["mfe_per_nt"]

    # --- local accessibility ---------------------------------------------
    thirds = np.linspace(0, n, 4).astype(int)
    profiles = {}
    for w in PLFOLD_WINDOWS:
        p = _unpaired_profile(r, w)
        profiles[w] = p
        f[f"up{w}_mean"] = float(p.mean())
        f[f"up{w}_5p"] = float(p[thirds[0]:thirds[1]].mean())
        f[f"up{w}_mid"] = float(p[thirds[1]:thirds[2]].mean())
        f[f"up{w}_3p"] = float(p[thirds[2]:thirds[3]].mean())
        f[f"up{w}_first100"] = float(p[:100].mean())
        f[f"up{w}_last150"] = float(p[-150:].mean())
        f[f"up{w}_sd"] = float(p.std())
        f[f"up{w}_3p_minus_5p"] = f[f"up{w}_3p"] - f[f"up{w}_5p"]

    # --- polypyrimidine tract: how long, and how exposed ------------------
    t_start, t_len = _longest_pyrimidine_tract(s)
    f["pyr_tract_len"] = float(t_len)
    p40 = profiles[PLFOLD_WINDOWS[0]]
    f["pyr_tract_accessibility"] = (
        float(p40[t_start:t_start + t_len].mean()) if t_len else 0.0)
    # exposure of the tract relative to the rest of the molecule
    f["pyr_tract_acc_vs_mean"] = f["pyr_tract_accessibility"] - f[f"up40_mean"]

    # --- start-codon geometry --------------------------------------------
    augs = [i for i in range(n - 2) if s[i:i + 3] == "ATG"]
    f["n_aug"] = float(len(augs))
    f["aug_per_kb"] = len(augs) / n * 1000
    if augs:
        last = augs[-1]
        f["dist_3p_to_aug"] = float(n - last)
        f["dist_3p_to_aug_rel"] = (n - last) / n
        f["kozak_score"] = _kozak_score(s, last)
        lo, hi = max(0, last - 10), min(n, last + 13)
        f["aug_accessibility"] = float(p40[lo:hi].mean())
    else:
        f["dist_3p_to_aug"] = float(n)
        f["dist_3p_to_aug_rel"] = 1.0
        f["kozak_score"] = 0.0
        f["aug_accessibility"] = 0.0

    return f


def _worker(item):
    key, seq = item
    try:
        return key, compute(seq)
    except Exception as exc:                                  # noqa: BLE001
        return key, {"_error": repr(exc)}


# --------------------------------------------------------------------------
# cache + parallel driver
# --------------------------------------------------------------------------

def _load_cache() -> pd.DataFrame:
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    return pd.DataFrame()


def _log(msg: str) -> None:
    print(msg, flush=True, file=sys.stderr)


def precompute(seqs, n_workers: int = None, chunk_report: int = 25) -> pd.DataFrame:
    """Fill the cache for `seqs`, computing only what is missing. Returns the cache."""
    paths.ensure_dirs()
    cache = _load_cache()
    have = set(cache.index) if len(cache) else set()

    todo = {}
    for s in seqs:
        k = _key(s)
        if k not in have:
            todo[k] = s

    if not todo:
        _log(f"[structure] cache hit for all {len(seqs)} sequences")
        return cache

    n_workers = n_workers or max(1, min(14, (os.cpu_count() or 2) - 2))
    total = len(todo)
    _log(f"[structure] computing {total} sequences on {n_workers} workers "
         f"(cached: {len(have)})")

    # longest first: the O(n^3) tail dominates, so it should not land last
    items = sorted(todo.items(), key=lambda kv: -len(kv[1]))
    results, errors = {}, 0
    t0 = time.time()

    with mp.Pool(n_workers) as pool:
        for i, (key, feats) in enumerate(pool.imap_unordered(_worker, items, chunksize=1), 1):
            if "_error" in feats:
                errors += 1
                _log(f"[structure] FAILED {key[:8]}: {feats['_error']}")
            else:
                results[key] = feats
            if i % chunk_report == 0 or i == total:
                el = time.time() - t0
                rate = i / el
                _log(f"[structure] {i}/{total}  {i / total:5.1%}  "
                     f"{el / 60:5.1f} min elapsed  ~{(total - i) / rate / 60:5.1f} min left")

    if errors:
        _log(f"[structure] {errors} sequence(s) failed")

    fresh = pd.DataFrame.from_dict(results, orient="index")
    cache = pd.concat([cache, fresh]) if len(cache) else fresh
    cache.to_parquet(CACHE)
    _log(f"[structure] wrote {CACHE} — {len(cache)} sequences, {cache.shape[1]} features")
    return cache


def add(df: pd.DataFrame) -> pd.DataFrame:
    """(df) -> DataFrame of structural features, indexed like `df`."""
    seqs = df["sequence"].to_numpy()
    cache = precompute(seqs)

    keys = [_key(s) for s in seqs]
    missing = [k for k in keys if k not in cache.index]
    if missing:
        raise RuntimeError(f"{len(missing)} sequence(s) missing from the structure cache")

    out = cache.loc[keys].reset_index(drop=True)
    out.index = df.index
    out.columns = [f"str_{c}" for c in out.columns]
    return out.astype(np.float32)


if __name__ == "__main__":
    from .. import data

    df = data.load_train()
    t0 = time.time()
    cache = precompute(df.sequence.to_numpy())
    _log(f"[structure] done in {(time.time() - t0) / 60:.1f} min")
