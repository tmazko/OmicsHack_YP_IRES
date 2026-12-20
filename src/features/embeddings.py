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

#: Paths of PCA bases this process fitted and froze, for the run log.
_CACHE_NOTE: list = []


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


def _pca_path(pooling: str, n_components) -> "paths.Path":
    return paths.ARTIFACTS / f"embeddings_pca_{pooling}_{n_components}.joblib"


def _project(emb: np.ndarray, pooling: str, n_components) -> np.ndarray:
    """Project onto a PCA basis that is fitted **once** and then frozen on disk.

    This matters, and it is not a detail. The basis used to be refitted on
    whatever array happened to be loaded. Compute the benchmark's embeddings,
    and the stored matrix is no longer the one the model was trained on: the
    components rotate, every learned split lands somewhere else, and nothing
    raises -- the predictions are simply wrong. Freezing the fitted PCA next to
    the embeddings makes training and inference share one basis by construction.

    Delete `embeddings_pca_*.joblib` to refit, e.g. after recomputing the
    embeddings with a different model.
    """
    if n_components is None:
        return emb
    key = (pooling, n_components)
    if key not in _PCA_CACHE:
        import joblib
        from sklearn.decomposition import PCA

        path = _pca_path(pooling, n_components)
        if path.exists():
            _PCA_CACHE[key] = joblib.load(path)
        else:
            k = min(n_components, *emb.shape)
            pca = PCA(n_components=k, random_state=0).fit(emb)
            paths.ensure_dirs()
            joblib.dump(pca, path)
            _CACHE_NOTE.append(str(path))
            _PCA_CACHE[key] = pca

    pca = _PCA_CACHE[key]
    if emb.shape[1] != pca.n_features_in_:
        raise ValueError(
            f"{_pca_path(pooling, n_components).name} was fitted on "
            f"{pca.n_features_in_}-dimensional embeddings but these are "
            f"{emb.shape[1]}-dimensional. Delete it to refit."
        )
    return pca.transform(emb)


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
