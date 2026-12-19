"""One column: how IRES-like a sequence looks to a model trained on Rfam.

The information here comes from outside our 1686 measurements, which is the
whole point of it -- everything else in `features/` is a different view of the
same training set. A LightGBM classifier is trained on

    positives : 3257 de-duplicated Rfam full-region hits of the 32 families
                whose name or description says "IRES"
    negatives : the same sequences dinucleotide-shuffled (composition and
                local dinucleotide bias held fixed), their reverse
                complements, and internal fragments of RefSeq viral genomes
                taken at least 1500 nt from the 5' end

and its predicted probability is handed to the main model as a feature. The
classifier never sees a YP-Biotech label, so this leaks nothing: the column is
a deterministic function of the sequence, available for the benchmark exactly
as it is for training.

`seq_length` is deliberately not among the classifier's inputs. The Rfam hits
have a median length of 217 nt against our 619; a classifier allowed to see
length would learn which database a sequence came from.

How to rebuild the artifact, and what it scored, are in `docs/warmup.md`.
"""

import numpy as np
import pandas as pd

from .. import paths
from . import kmer

CLASSIFIER = paths.ARTIFACTS / "external_ires_clf.joblib"

_CACHE: dict = {}


def available() -> bool:
    return CLASSIFIER.exists()


def _load():
    if "bundle" not in _CACHE:
        import joblib

        if not CLASSIFIER.exists():
            raise FileNotFoundError(
                f"{CLASSIFIER} not found. It is built once from Rfam and RefSeq; "
                "see docs/warmup.md for the procedure. The build needs network "
                "access, so it is an artifact rather than a step of training."
            )
        _CACHE["bundle"] = joblib.load(CLASSIFIER)
    return _CACHE["bundle"]


def add(df: pd.DataFrame) -> pd.DataFrame:
    """(df) -> one column, the external classifier's P(IRES)."""
    bundle = _load()
    X = kmer.add(df)[bundle["columns"]]
    p = bundle["clf"].predict_proba(X.to_numpy(np.float32))[:, 1]
    return pd.DataFrame({"ext_ires_score": p.astype(np.float32)}, index=df.index)
