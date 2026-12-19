"""Nucleotide foundation model embeddings, computed on Colab and loaded here.

The `.npy` files come from `notebooks/colab_embeddings.ipynb`: run it on a GPU
runtime once, download the zip, unpack it into `experiments/artifacts/`. This
module only loads them — nothing here touches a GPU or a network.

Expected in `experiments/artifacts/`:

    embeddings_mean.npy    (n, dim)   masked mean over tokens
    embeddings_max.npy     (n, dim)   masked max over tokens
    embeddings_cls.npy     (n, dim)   the CLS / BOS token
    guids.npy              (n,)       row order, must match the training TSV
    embeddings_meta.json             which model produced them (optional)

Two things this module insists on.

**Rows are matched by guid, never by position.** The arrays are saved in
training-set order, but a benchmark CSV is a different set in a different
order. Lining embeddings up by row index would silently attach each sequence's
features to a different sequence, and cross-validation would not show it — the
scores would just be quietly meaningless.

**The embedding is compressed by default.** The raw vector is 640-1024 columns
against 1686 rows and ~1500 identity clusters. Handed to LightGBM whole, it
overfits and drowns out the k-mers. `N_COMPONENTS` PCA components are fitted
once over the cached matrix and reused; set it to `None` to pass the raw
vector, if you want to measure that.
"""

import json

import numpy as np
import pandas as pd

from .. import paths

#: Which pooling to use. Try the others on CV before settling.
POOLING = "mean"

#: PCA components kept. None passes the raw embedding through.
N_COMPONENTS = 64

#: PCA is fitted on the cached matrix and reused for every later call, so the
#: training and the benchmark land in the same space.
_PCA_CACHE: dict = {}


def _artifact(name):
    return paths.ARTIFACTS / name


def available() -> bool:
    return _artifact(f"embeddings_{POOLING}.npy").exists() and _artifact("guids.npy").exists()


def describe() -> str:
    meta = _artifact("embeddings_meta.json")
    if meta.exists():
        m = json.loads(meta.read_text())
        return f"{m.get('model', '?')} dim={m.get('dim', '?')} n={m.get('n', '?')}"
    return "unknown model (embeddings_meta.json missing)"


def _load(pooling: str):
    emb_path, guid_path = _artifact(f"embeddings_{pooling}.npy"), _artifact("guids.npy")
    if not emb_path.exists() or not guid_path.exists():
        raise FileNotFoundError(
            f"{emb_path.name} / {guid_path.name} not found in {paths.ARTIFACTS}.\n"
            "Embeddings are computed on Colab, not here: run\n"
            "  notebooks/colab_embeddings.ipynb  on a GPU runtime,\n"
            "download ires_embeddings.zip and unpack its out/ contents into\n"
            f"  {paths.ARTIFACTS}\n"
            "Expected: embeddings_mean.npy, embeddings_max.npy, embeddings_cls.npy, guids.npy"
        )
    emb = np.load(emb_path)
    guids = np.load(guid_path, allow_pickle=True).astype(str)
    if len(emb) != len(guids):
        raise ValueError(f"{emb_path.name} has {len(emb)} rows but guids.npy has {len(guids)}")
    if not np.isfinite(emb).all():
        raise ValueError(f"{emb_path.name} contains NaN or Inf — recompute it")
    return emb, guids


def _project(emb: np.ndarray, pooling: str, n_components) -> np.ndarray:
    if n_components is None:
        return emb
    key = (pooling, n_components)
    if key not in _PCA_CACHE:
        from sklearn.decomposition import PCA

        k = min(n_components, *emb.shape)
        pca = PCA(n_components=k, random_state=0).fit(emb)
        _PCA_CACHE[key] = pca
    return _PCA_CACHE[key].transform(emb)


def add(df: pd.DataFrame, pooling: str = None, n_components=...) -> pd.DataFrame:
    """(df) -> DataFrame of embedding features, indexed like `df`.

    Rows are looked up by guid. A guid with no embedding is an error, not a
    row of zeros: a silently empty feature block is worse than a crash.
    """
    pooling = pooling or POOLING
    n_components = N_COMPONENTS if n_components is ... else n_components

    emb, guids = _load(pooling)
    projected = _project(emb, pooling, n_components)

    lookup = {g: i for i, g in enumerate(guids)}
    want = df["guid"].astype(str).to_numpy()
    missing = [g for g in want if g not in lookup]
    if missing:
        raise KeyError(
            f"{len(missing)} sequence(s) have no embedding, e.g. {missing[:3]}. "
            "Recompute the embeddings for this set on Colab."
        )

    rows = projected[[lookup[g] for g in want]]
    cols = [f"plm_{pooling}_{i}" for i in range(rows.shape[1])]
    return pd.DataFrame(rows.astype(np.float32), columns=cols, index=df.index)
