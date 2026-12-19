"""IRES activity prediction for circular RNA — KSE Winter Omics Hackathon 2026.

Predicts the activity of an arbitrary RNA sequence as an IRES, relative to the
PV IRES reference, in three cell types (myotubes, CD8+ T cells, hepatocytes).

    python ires.py train                    # grouped CV report, then fit on all data
    python ires.py predict IN.csv OUT.csv   # submission-formatted CSV in, predictions out
"""
import sys, itertools, warnings
import numpy as np, pandas as pd, joblib, lightgbm as lgb
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score

warnings.filterwarnings("ignore")

SEED = 0
K = 5
W_ACT = 3.0
SEEDS = (0, 1, 2)
TRAIN_TSV = "data/WinOmicsHack_YP_IRES_train.tsv"
MODEL_PATH = "model.joblib"

CELLS = ["mtubes", "tcell", "hepa"]
PAIRS = [("mtubes", "tcell"), ("mtubes", "hepa"), ("tcell", "hepa")]
R_LO = 0.1247
R_HI = {"mtubes": 0.4911, "tcell": 0.6976, "hepa": 0.3858}
PARAMS = dict(n_estimators=600, learning_rate=0.04, num_leaves=31, min_child_samples=20,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.4,
              verbose=-1, random_state=SEED, n_jobs=-1)

clip01 = lambda x: 0.0 if not np.isfinite(x) else min(max(x, 0.0), 1.0)
KMERS = ["".join(p) for p in itertools.product("ACGT", repeat=K)]
KIDX = {k: i for i, k in enumerate(KMERS)}


def featurize(seqs):
    """k-mer composition + length + GC. Everything is computable from sequence
    alone, because the benchmark provides guid and sequence and nothing else."""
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


def score(true_df, pred_df):
    """The four scored blocks, exactly as in Submission/scoring_leaflet.pdf."""
    t = true_df.set_index("guid")
    p = pred_df.set_index("guid").reindex(t.index)
    pv = p[["rel_" + c for c in CELLS]].to_numpy(float)
    assert np.isfinite(pv).all() and (pv > 0).all(), "predictions must be finite and > 0"

    y = {c: np.log2(t["rel_" + c].to_numpy(float)) for c in CELLS}
    yh = {c: np.log2(p["rel_" + c].to_numpy(float)) for c in CELLS}

    s1 = s2 = s3 = 0.0
    per_cell = {}
    for c in CELLS:
        m = np.isfinite(y[c])
        a = (y[c][m] > 0).astype(int)
        pi = a.mean()
        auprc = average_precision_score(a, yh[c][m])
        b1 = 7 * clip01((auprc - pi) / (1 - pi))

        act = m & (y[c] > 0)
        rho = spearmanr(yh[c][act], y[c][act]).statistic
        b2 = 6 * clip01(rho)

        rmse = np.sqrt(np.mean((yh[c][act] - y[c][act]) ** 2))
        b3 = 5 * clip01((R_HI[c] - rmse) / (R_HI[c] - R_LO))

        s1 += b1; s2 += b2; s3 += b3
        per_cell[c] = dict(pi=pi, auprc=auprc, rho=rho, rmse=rmse, b1=b1, b2=b2, b3=b3)

    rho_d = []
    for c1, c2 in PAIRS:
        d, dh = y[c1] - y[c2], yh[c1] - yh[c2]
        m = np.isfinite(d) & np.isfinite(dh)
        rho_d.append(spearmanr(dh[m], d[m]).statistic)
    s4 = 21 * clip01(float(np.mean(rho_d)))

    return dict(S1=s1, S2=s2, S3=s3, S4=s4, total=s1 + s2 + s3 + s4,
                per_cell=per_cell, rho_delta=rho_d)


def calibrate(oof, Y):
    """Shared slope, per-cell offset.

    Blocks 1, 2 and 4 are rank based. A common positive slope with per-cell
    offsets leaves every one of their rankings untouched -- including block 4,
    where the pair difference maps to a*delta + const, monotone in delta.
    Only block 3 (log2 RMSE on actives) moves, so it is fitted directly here.
    For a fixed slope the optimal offset is the mean residual, in closed form,
    which leaves a one-dimensional search.
    """
    act = np.isfinite(Y) & (Y > 0)
    best = (-1.0, 1.0, np.zeros(3))
    for a in np.linspace(0.02, 2.0, 400):
        b = np.array([(Y[act[:, i], i] - a * oof[act[:, i], i]).mean() for i in range(3)])
        s3 = sum(5 * clip01((R_HI[c] - np.sqrt(np.mean(
                 (a * oof[act[:, i], i] + b[i] - Y[act[:, i], i]) ** 2))) / (R_HI[c] - R_LO))
                 for i, c in enumerate(CELLS))
        if s3 > best[0]:
            best = (s3, a, b)
    return best[1], best[2]


def to_submission(guid, sequence, z):
    out = pd.DataFrame({"guid": guid, "sequence": sequence})
    for i, c in enumerate(CELLS):
        out["rel_" + c] = np.clip(2.0 ** z[:, i], 1e-9, None)
    return out


def train():
    df = pd.read_csv(TRAIN_TSV, sep="\t")
    X = featurize(df.sequence.values)
    Y = np.column_stack([df["log2_" + c].values for c in CELLS])

    # folds by identity cluster, as the benchmark split was made
    oof = np.zeros_like(Y)
    for tr, va in GroupKFold(n_splits=5).split(X, groups=df.cluster):
        for ci in range(3):
            m = np.isfinite(Y[tr, ci]); yt = Y[tr, ci][m]
            w = np.where(yt > 0, W_ACT, 1.0)
            oof[va, ci] = np.mean([lgb.LGBMRegressor(**{**PARAMS, "random_state": s})
                                   .fit(X[tr][m], yt, sample_weight=w).predict(X[va])
                                   for s in SEEDS], 0)

    a, b = calibrate(oof, Y)
    cal = np.concatenate([[a], b])

    r = score(df, to_submission(df.guid, df.sequence, cal[0] * oof + cal[1:]))
    print({k: round(float(r[k]), 2) for k in ["S1", "S2", "S3", "S4", "total"]})
    print("rmse on actives:", {c: round(r["per_cell"][c]["rmse"], 3) for c in CELLS})

    models = {}
    for ci, c in enumerate(CELLS):
        m = np.isfinite(Y[:, ci]); yt = Y[m, ci]
        w = np.where(yt > 0, W_ACT, 1.0)
        models[c] = [lgb.LGBMRegressor(**{**PARAMS, "random_state": s})
                     .fit(X[m], yt, sample_weight=w) for s in SEEDS]
    joblib.dump({"models": models, "cal": cal}, MODEL_PATH)
    return r, df, oof, cal


def predict(in_csv, out_csv):
    d = pd.read_csv(in_csv)
    b = joblib.load(MODEL_PATH)
    X = featurize(d.sequence.values)
    z = np.column_stack([np.mean([m.predict(X) for m in b["models"][c]], 0) for c in CELLS])
    to_submission(d.guid, d.sequence, b["cal"][0] * z + b["cal"][1:]).to_csv(out_csv, index=False)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train()
    else:
        predict(sys.argv[2], sys.argv[3])
