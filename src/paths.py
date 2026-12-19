"""Every path in the project, derived from one root.

The root is `IRES_ROOT` if that environment variable is set, otherwise the
repository directory this file lives in. That is the whole trick that makes the
same code run locally and on Colab:

    # locally — nothing to do, the default is right
    from src.paths import TRAIN_TSV

    # on Colab
    !git clone https://github.com/tmazko/OmicsHack_YP_IRES.git /content/repo
    import os; os.environ["IRES_ROOT"] = "/content/repo"

Never hard-code a path anywhere else. If you need a new one, add it here.
"""

import os
import pathlib

ROOT = pathlib.Path(
    os.environ.get("IRES_ROOT", pathlib.Path(__file__).resolve().parents[1])
).resolve()

# organiser-provided inputs
TRAIN_TSV = ROOT / "Data" / "WinOmicsHack_YP_IRES_train.tsv"
SUBMISSION_TEMPLATE = ROOT / "Submission" / "submission_template.csv"

# optional extension data (bulk RNA-seq of the three cell types)
EXTENSION_DIR = ROOT / "Extension datasets" / "extension_rnaseq"
COUNTS_ALL = EXTENSION_DIR / "counts_all_celltypes.tsv"
GENE_INFO = EXTENSION_DIR / "gene_info.tsv"
SAMPLE_METADATA = EXTENSION_DIR / "sample_metadata.tsv"

# things we produce
EXPERIMENTS = ROOT / "experiments"
FOLDS_CSV = EXPERIMENTS / "folds.csv"
RESULTS_CSV = EXPERIMENTS / "results.csv"
ARTIFACTS = EXPERIMENTS / "artifacts"  # gitignored: models, embeddings, caches
MODEL_PATH = ARTIFACTS / "model.joblib"


def ensure_dirs() -> None:
    """Create the output directories if they are missing."""
    EXPERIMENTS.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
