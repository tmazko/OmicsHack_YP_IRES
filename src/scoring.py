"""The four automatically scored blocks, exactly as in `Submission/scoring_leaflet.pdf`.

75 points: S1 (21) + S2 (18) + S3 (15) + S4 (21). Every constant below is from
the leaflet; nothing here is invented.

Use `score()` for every decision you make. Do not steer on a proxy metric —
plain RMSE or AUC will happily point you away from points.

Three properties of the scoring worth holding in your head:

* **Blocks 1, 2 and 4 are rank based.** A monotone transform of the predictions
  with one slope shared across all three cell types leaves all three untouched.
  That is what makes the calibration in `models.py` free.
* **A per-cell-type slope breaks block 4.** Block 4 ranks the pair difference
  `yhat_c - yhat_c'`. With a shared slope `a` that maps to `a * delta + const`,
  monotone in delta, so the ranking survives. With different slopes it does not.
  Per-cell *offsets* are fine — they cancel in the difference up to a constant.
* **Blocks 2 and 3 are the same fight.** Both are scored on true actives only.
  If you have no signal among the actives, both are near zero no matter what
  you do to the calibration.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from .data import CELLS, PAIRS

#: Assay floor: 15 % RSD over n=3 replicates, as a log2 SD. Full marks on block
#: 3 at or below this. Same for every cell type.
R_LO = 0.1247

#: log2 RMSE of the constant predictor on the *benchmark* actives. Block 3
#: scores zero at or above this, so a submission that does not beat one number
#: per cell type gets nothing from block 3.
R_HI = {"mtubes": 0.4911, "tcell": 0.6976, "hepa": 0.3858}

#: Mean log2 activity of the training actives — the constant predictor itself.
#: Recomputing it from the full training set reproduces these to four decimals.
KAPPA = {"mtubes": 0.8518, "tcell": 1.0658, "hepa": 0.6422}


def clip01(x) -> float:
    """clip(x, 0, 1), with a non-finite input (e.g. an undefined Spearman) as 0."""
    x = float(x)
    return 0.0 if not np.isfinite(x) else min(max(x, 0.0), 1.0)


def constant_predictor_rmse(y: np.ndarray, active: np.ndarray) -> dict:
    """log2 RMSE of `yhat = KAPPA[c]` on the actives of whatever set you pass.

    On the benchmark this is by definition `R_HI`. On the training set it is
    *not* — see `score(..., local_s3_correction=True)` below.
    """
    out = {}
    for i, c in enumerate(CELLS):
        a = y[active[:, i], i]
        out[c] = float(np.sqrt(np.mean((a - KAPPA[c]) ** 2))) if len(a) else np.nan
    return out


def score(true_df: pd.DataFrame, pred_df: pd.DataFrame, local_s3_correction: bool = False) -> dict:
    """Score a submission against ground truth.

    `true_df` needs `guid` and either `rel_*` or `log2_*` per cell type;
    `pred_df` is a submission: `guid` plus strictly positive finite `rel_*`.

    Parameters
    ----------
    local_s3_correction
        Rescale the block-3 RMSE before comparing it to `R_HI`. **Set this to
        True whenever you score cross-validation predictions on the training
        set, and leave it False when you score against real benchmark labels.**

        Why this is needed, because it is not obvious. `R_HI` was measured by
        the organisers on the *benchmark* actives, but we validate on the
        *training* actives, and the two sets are not equally spread. The
        constant predictor scores

            benchmark:  0.4911 / 0.6976 / 0.3858   (= R_HI, from the leaflet)
            training:   0.6614 / 0.7677 / 0.4345   (measured here)

        The training actives are the wider set. Compare a training CV RMSE to
        `R_HI` directly and block 3 reads zero even for a model with real
        signal — which is exactly what the original baseline notebook reported.

        After shrinkage-to-the-mean calibration the RMSE on a set is roughly
        `sd_actives * sqrt(1 - rho^2)`, i.e. it scales with how spread that set
        is. So to predict what the same model will score on the benchmark we
        rescale by the ratio of the two spreads:

            RMSE_scaled_c = RMSE_cv_c * (R_HI_c / R_HI_train_c)

        `R_HI_train_c` is recomputed from the rows being scored, so it stays
        correct on a subset. Note the consequence: on the benchmark, block 3 is
        strictly positive for any rho > 0 — it is small, not unreachable.

    Returns
    -------
    dict with S1..S4, `total`, `per_cell` (pi, auprc, rho, rmse, rmse_scaled,
    b1, b2, b3) and `rho_delta` (the three pairwise Spearman values of block 4).
    """
    t = true_df.set_index("guid")
    p = pred_df.set_index("guid").reindex(t.index)

    pv = p[[f"rel_{c}" for c in CELLS]].to_numpy(float)
    if not np.isfinite(pv).all() or not (pv > 0).all():
        raise ValueError("predictions must be finite and strictly positive")

    if f"log2_{CELLS[0]}" in t.columns:
        y = {c: t[f"log2_{c}"].to_numpy(float) for c in CELLS}
    else:
        y = {c: np.log2(t[f"rel_{c}"].to_numpy(float)) for c in CELLS}
    yh = {c: np.log2(p[f"rel_{c}"].to_numpy(float)) for c in CELLS}

    ymat = np.column_stack([y[c] for c in CELLS])
    actmat = np.isfinite(ymat) & (ymat > 0)
    rhi_local = constant_predictor_rmse(ymat, actmat)

    s1 = s2 = s3 = 0.0
    per_cell = {}
    for i, c in enumerate(CELLS):
        meas = np.isfinite(y[c])

        # Block 1 — AUPRC over all measured sequences, normalised by pi.
        a = (y[c][meas] > 0).astype(int)
        pi = float(a.mean())
        auprc = float(average_precision_score(a, yh[c][meas]))
        b1 = 7 * clip01((auprc - pi) / (1 - pi))

        # Block 2 — Spearman on true actives only.
        act = meas & (y[c] > 0)
        rho = spearmanr(yh[c][act], y[c][act]).statistic
        b2 = 6 * clip01(rho)

        # Block 3 — double-capped log2 RMSE on true actives only.
        rmse = float(np.sqrt(np.mean((yh[c][act] - y[c][act]) ** 2)))
        rmse_scaled = rmse * (R_HI[c] / rhi_local[c]) if local_s3_correction else rmse
        b3 = 5 * clip01((R_HI[c] - rmse_scaled) / (R_HI[c] - R_LO))

        s1 += b1
        s2 += b2
        s3 += b3
        per_cell[c] = dict(pi=pi, auprc=auprc, rho=float(rho), rmse=rmse,
                           rmse_scaled=float(rmse_scaled), b1=b1, b2=b2, b3=b3)

    # Block 4 — Spearman of the predicted vs measured pairwise delta.
    rho_delta = []
    for c1, c2 in PAIRS:
        d, dh = y[c1] - y[c2], yh[c1] - yh[c2]
        m = np.isfinite(d) & np.isfinite(dh)
        rho_delta.append(float(spearmanr(dh[m], d[m]).statistic))
    s4 = 21 * clip01(np.mean(rho_delta))

    return dict(S1=s1, S2=s2, S3=s3, S4=s4, total=s1 + s2 + s3 + s4,
                per_cell=per_cell, rho_delta=rho_delta,
                rhi_local=rhi_local, s3_corrected=local_s3_correction)


def format_report(r: dict) -> str:
    """One human-readable block, for printing after a CV run."""
    lines = [
        f"S1={r['S1']:.2f}/21  S2={r['S2']:.2f}/18  S3={r['S3']:.2f}/15  "
        f"S4={r['S4']:.2f}/21  ->  total={r['total']:.2f}/75"
        + ("   (S3 locally corrected)" if r["s3_corrected"] else "")
    ]
    for c in CELLS:
        p = r["per_cell"][c]
        lines.append(
            f"  {c:7s} pi={p['pi']:.3f} auprc={p['auprc']:.3f} rho={p['rho']:+.3f} "
            f"rmse={p['rmse']:.3f} (scaled {p['rmse_scaled']:.3f})"
            f"  ->  b1={p['b1']:.2f} b2={p['b2']:.2f} b3={p['b3']:.2f}"
        )
    lines.append("  rho on deltas: " + ", ".join(
        f"{a}/{b}={v:+.3f}" for (a, b), v in zip(PAIRS, r["rho_delta"])))
    return "\n".join(lines)
