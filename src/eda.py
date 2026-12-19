"""Computations behind the EDA notebook.

The notebook stays thin: it calls these and draws. Anything here that earns its
keep should be ported into a feature module (`src/features/*.py`) by whoever
owns that module — the sequence scans at the bottom are deliberately written as
plain functions over a sequence string so they port cleanly.

Nothing here may be used as a model feature directly: these read `cluster`,
`family` and the targets, which the benchmark will not have.
"""

import itertools
import re

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from .data import CELLS, PAIRS

PURINES = set("AG")
PYRIMIDINES = set("CT")


# --------------------------------------------------------------------------
# composition and targets
# --------------------------------------------------------------------------

def gc(seq: str) -> float:
    s = seq.upper()
    return (s.count("G") + s.count("C")) / len(s)


def add_basic(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the handful of descriptive columns the notebook plots against."""
    out = df.copy()
    out["gc"] = [gc(s) for s in out.sequence]
    out["len"] = out.sequence.str.len()
    return out


def composition_table(df: pd.DataFrame) -> pd.DataFrame:
    """Warm-up deliverable: where the sequences come from, and how they behave.

    One row per taxonomic family, with how many sequences, how many identity
    clusters, and the active fraction in each cell type.
    """
    d = df.copy()
    d["family"] = d["family"].fillna("").replace("", "unannotated")
    rows = []
    for fam, g in d.groupby("family"):
        row = {"family": fam, "n": len(g), "clusters": g.cluster.nunique(),
               "median_len": int(g.sequence.str.len().median()),
               "median_gc": round(float(np.median([gc(s) for s in g.sequence])), 3)}
        for c in CELLS:
            y = g[f"log2_{c}"].to_numpy(float)
            y = y[np.isfinite(y)]
            row[f"active_{c}"] = round(float((y > 0).mean()), 3) if len(y) else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)


def target_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per cell type: n measured, pi, kappa, spread of the actives."""
    rows = []
    for c in CELLS:
        y = df[f"log2_{c}"].to_numpy(float)
        m = np.isfinite(y)
        a = y[m & (y > 0)]
        rows.append({"cell": c, "n_measured": int(m.sum()), "n_missing": int((~m).sum()),
                     "pi": round(float((y[m] > 0).mean()), 3),
                     "kappa": round(float(a.mean()), 4),
                     "sd_actives": round(float(a.std(ddof=0)), 4),
                     "median_all": round(float(np.median(y[m])), 3),
                     "min": round(float(y[m].min()), 2), "max": round(float(y[m].max()), 2)})
    return pd.DataFrame(rows)


def cross_cell_spearman(df: pd.DataFrame) -> pd.DataFrame:
    """Spearman between the three cell types, on rows measured in all three."""
    sub = df[[f"log2_{c}" for c in CELLS]].dropna()
    m = sub.corr(method="spearman")
    m.index = CELLS
    m.columns = CELLS
    return m


def delta_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Spread of the pairwise log2 differences — what block 4 is scored on."""
    rows = []
    for c1, c2 in PAIRS:
        d = (df[f"log2_{c1}"] - df[f"log2_{c2}"]).dropna().to_numpy()
        rows.append({"pair": f"{c1}-{c2}", "n": len(d), "mean": round(float(d.mean()), 3),
                     "sd": round(float(d.std(ddof=0)), 3),
                     "frac_nonzero_sign": round(float((d > 0).mean()), 3)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# clusters and missingness — the validation story
# --------------------------------------------------------------------------

def cluster_stats(df: pd.DataFrame) -> dict:
    sizes = df.cluster.value_counts()
    return {"n_sequences": len(df), "n_clusters": int(sizes.size),
            "singletons": int((sizes == 1).sum()),
            "multi": int((sizes > 1).sum()), "largest": int(sizes.max()),
            "size_counts": sizes.value_counts().sort_index()}


def within_cluster_agreement(df: pd.DataFrame, cell: str = "hepa", n_perm: int = 2000,
                             seed: int = 0) -> dict:
    """How often the members of a multi-member cluster share the same label.

    Compared against a permutation null: shuffle the labels across sequences,
    keep the cluster sizes. If the observed agreement sits far above the null,
    a plain KFold leaks, because near-duplicates land on both sides of a split.
    """
    col = f"active_{cell}"
    d = df[["cluster", col]].dropna()
    groups = [g[col].to_numpy() for _, g in d.groupby("cluster") if len(g) > 1]
    if not groups:
        return {}
    observed = float(np.mean([len(set(g)) == 1 for g in groups]))

    rng = np.random.default_rng(seed)
    labels = d[col].to_numpy()
    sizes = [len(g) for g in groups]
    null = np.empty(n_perm)
    for i in range(n_perm):
        shuffled = rng.permutation(labels)
        pos, agree = 0, []
        for s in sizes:
            agree.append(len(set(shuffled[pos:pos + s])) == 1)
            pos += s
        null[i] = np.mean(agree)
    return {"cell": cell, "n_multi_clusters": len(groups), "observed": observed,
            "null_mean": float(null.mean()), "null_p95": float(np.quantile(null, 0.95)),
            "p_value": float((null >= observed).mean()), "null": null}


def missingness_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Compare the rows missing a hepa measurement against the rest.

    They are not a random subset, which is why they must be masked per cell
    type rather than dropped or imputed.
    """
    miss = df[f"log2_hepa"].isna()
    rows = []
    for name, g in [("missing hepa", df[miss]), ("rest", df[~miss])]:
        row = {"group": name, "n": len(g),
               "frac_picornaviridae": round(float((g.family == "Picornaviridae").mean()), 3),
               "median_len": int(g.sequence.str.len().median()),
               "median_gc": round(float(np.median([gc(s) for s in g.sequence])), 3)}
        for c in ["mtubes", "tcell"]:
            y = g[f"log2_{c}"].to_numpy(float)
            row[f"active_{c}"] = round(float((y[np.isfinite(y)] > 0).mean()), 3)
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# sequence signal — what the features should be
# --------------------------------------------------------------------------

def kmer_enrichment(X: pd.DataFrame, df: pd.DataFrame, cell: str, k_cols=None,
                    top: int = 15) -> pd.DataFrame:
    """Which k-mers separate actives from inactives, as a rank-based AUC.

    AUC is Mann-Whitney U over |A|*|B|, so 0.5 is no signal and the distance
    from 0.5 is the effect size. Rank based, so it does not care that the k-mer
    frequencies are tiny.
    """
    k_cols = k_cols or [c for c in X.columns if c.startswith("kmer_")]
    y = df[f"log2_{cell}"].to_numpy(float)
    m = np.isfinite(y)
    a = (y[m] > 0)
    Xa = X.loc[m, k_cols].to_numpy()

    pos, neg = Xa[a], Xa[~a]
    n_pos, n_neg = len(pos), len(neg)
    aucs = np.empty(len(k_cols))
    for j in range(len(k_cols)):
        u = mannwhitneyu(pos[:, j], neg[:, j], alternative="two-sided").statistic
        aucs[j] = u / (n_pos * n_neg)

    out = pd.DataFrame({"kmer": [c.removeprefix("kmer_") for c in k_cols], "auc": aucs})
    out["effect"] = (out.auc - 0.5).abs()
    out = out.sort_values("effect", ascending=False).head(top).reset_index(drop=True)
    out["direction"] = np.where(out.auc > 0.5, "enriched in actives", "depleted in actives")
    out["gc"] = [gc(k) for k in out.kmer]
    out["pyrimidine_frac"] = [sum(ch in PYRIMIDINES for ch in k) / len(k) for k in out.kmer]
    return out


def longest_pyrimidine_run(seq: str) -> int:
    """Longest uninterrupted C/T stretch — the crude polypyrimidine tract proxy.

    PTBP1 binds polypyrimidine tracts, and PTBP1 is the ITAF that separates
    hepatocytes from the other two cell types, so this is the first thing to
    check before building the real structural features.
    """
    runs = re.findall(r"[CT]+", seq.upper())
    return max((len(r) for r in runs), default=0)


def pyrimidine_fraction(seq: str, window=None) -> float:
    s = seq.upper()
    if window is not None:
        s = s[window[0]:window[1]] if window[0] >= 0 else s[window[0]:]
    return sum(ch in PYRIMIDINES for ch in s) / max(len(s), 1)


def count_aug(seq: str) -> int:
    return len(re.findall("(?=ATG)", seq.upper()))


def positional_gc(seq: str, n_parts: int = 3) -> list:
    s = seq.upper()
    edges = np.linspace(0, len(s), n_parts + 1).astype(int)
    return [gc(s[edges[i]:edges[i + 1]]) for i in range(n_parts)]


def sequence_scans(df: pd.DataFrame) -> pd.DataFrame:
    """Cheap sequence-derived diagnostics, one row per sequence.

    Every one of these is computable from `sequence` alone, so anything that
    shows signal here is a legitimate candidate for a feature module.
    """
    s = df.sequence.str.upper()
    out = pd.DataFrame(index=df.index)
    out["gc"] = [gc(x) for x in s]
    out["len"] = s.str.len()
    out["pyr_frac"] = [pyrimidine_fraction(x) for x in s]
    out["pyr_frac_3p150"] = [pyrimidine_fraction(x, (-150, None)) for x in s]
    out["longest_pyr_run"] = [longest_pyrimidine_run(x) for x in s]
    out["n_aug"] = [count_aug(x) for x in s]
    out["aug_per_kb"] = out.n_aug / out["len"] * 1000
    gcpos = np.array([positional_gc(x) for x in s])
    out["gc_5p"], out["gc_mid"], out["gc_3p"] = gcpos[:, 0], gcpos[:, 1], gcpos[:, 2]
    out["gc_skew_3p_5p"] = out.gc_3p - out.gc_5p
    return out


def scan_vs_target(scans: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Spearman of each scan against log2 activity, per cell type.

    Two columns per cell type: the correlation over everything (does it predict
    *whether* a sequence is active — block 1) and over the actives only (does it
    predict *how* active — blocks 2 and 3, where we currently have nothing).
    """
    rows = []
    for col in scans.columns:
        row = {"feature": col}
        x = scans[col].to_numpy(float)
        for c in CELLS:
            y = df[f"log2_{c}"].to_numpy(float)
            m = np.isfinite(y)
            row[f"{c}_all"] = round(float(pd.Series(x[m]).corr(pd.Series(y[m]), method="spearman")), 3)
            act = m & (y > 0)
            row[f"{c}_act"] = round(float(pd.Series(x[act]).corr(pd.Series(y[act]), method="spearman")), 3)
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# extension RNA-seq — cell-type descriptors
# --------------------------------------------------------------------------

#: IRES trans-acting factors and core initiation machinery worth looking at.
ITAF_GENES = ["PCBP1", "PCBP2", "PTBP1", "PTBP2", "PTBP3", "SSB", "HNRNPA1",
              "HNRNPC", "EIF4G1", "EIF4G2", "EIF4E", "EIF3D", "CSDE1", "SYNCRIP",
              "NCL", "DDX3X", "GEMIN5", "SRSF1", "RPS25", "PABPC1", "RPLP0"]

SAMPLE_GROUPS = {"mtubes": "myotubes", "hepa": "hepatocytes", "tcell": "cd8_tcells"}


def itaf_cpm(counts_path, gene_info_path, metadata_path, genes=None) -> pd.DataFrame:
    """Mean CPM per cell type for the ITAF gene list.

    CPM only — depth differs by a factor of ~5 between the three GEO series, so
    these are 'which genes are on where', not a calibrated fold change.
    """
    genes = genes or ITAF_GENES
    info = pd.read_csv(gene_info_path, sep="\t")
    meta = pd.read_csv(metadata_path, sep="\t")
    counts = pd.read_csv(counts_path, sep="\t", index_col=0)

    cpm = counts / counts.sum(axis=0) * 1e6
    sym = info.set_index("GeneID")["symbol"]
    cpm = cpm.loc[cpm.index.intersection(sym.index)]
    cpm["symbol"] = sym.reindex(cpm.index).to_numpy()
    cpm = cpm[cpm.symbol.isin(genes)].groupby("symbol").max()

    out = pd.DataFrame(index=cpm.index)
    for cell, group in SAMPLE_GROUPS.items():
        samples = meta.loc[meta.cell_type == group, "sample_id"]
        out[cell] = cpm[[s for s in samples if s in cpm.columns]].mean(axis=1)
    return out.loc[[g for g in genes if g in out.index]]
