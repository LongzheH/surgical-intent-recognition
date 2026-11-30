"""Evaluation metrics.

Besides standard accuracy / macro-F1 we report two metrics that matter for a
hand-guided surgical robot and that frame-wise accuracy hides:

* **transition accuracy** – accuracy restricted to frames within ±``radius``
  of a label change (onsets / releases). ~95 % of frames are steady-state and
  trivially classified, so this is where models actually differ.
* **onset detection delay** – for each STOP→direction onset, how long (in
  frames ≈ ms) after the true onset the model first outputs the correct
  direction for ``hold`` consecutive frames. Negative = anticipated.

Regression is reported in physical units (N) together with the *skill score*
``1 - MSE_model / MSE_persistence``; the persistence forecast (repeat the last
frame) is the honest baseline for 1-step force prediction.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, r2_score

from ..constants import CLASS_NAMES, NUM_CLASSES


def classification_metrics(y_true, y_pred) -> dict:
    labels = list(range(NUM_CLASSES))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    recall = cm.diagonal() / np.maximum(cm.sum(1), 1)
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "recall": {CLASS_NAMES[i]: float(recall[i]) for i in labels},
        "confusion": cm.tolist(),
    }


def distance_to_change(labels: np.ndarray) -> np.ndarray:
    """Frames to the nearest label change within one recording."""
    T = len(labels)
    change = np.flatnonzero(np.diff(labels) != 0) + 1
    if len(change) == 0:
        return np.full(T, T, dtype=np.int64)
    t = np.arange(T)
    pos = np.searchsorted(change, t)
    left = np.abs(t - change[np.clip(pos - 1, 0, len(change) - 1)])
    right = np.abs(change[np.clip(pos, 0, len(change) - 1)] - t)
    return np.minimum(left, right)


def onset_delays(t_pred: np.ndarray, y_pred: np.ndarray, labels: np.ndarray, hold: int = 5,
                 min_rest: int = 200, max_lead: int = 150, max_lag: int = 500) -> list[float]:
    """Detection delay for every STOP→active onset of one recording.

    Only onsets preceded by at least ``min_rest`` true STOP frames are scored.
    The decision time is the start of the run of correct predictions that
    covers (or first follows, with at least ``hold`` frames) the onset ``tau``;
    a run starting before ``tau`` = anticipation (credited up to ``max_lead``).
    ``t_pred[i]`` is the frame at which prediction ``y_pred[i]`` was *made*
    (end of input window), regardless of the prediction horizon.
    """
    onsets = np.flatnonzero((labels[1:] != 0) & (labels[:-1] == 0)) + 1
    pred_at = np.full(len(labels), -1, dtype=np.int64)
    pred_at[t_pred] = y_pred
    delays = []
    for tau in onsets:
        if tau < min_rest or np.any(labels[tau - min_rest : tau] != 0):
            continue
        target = labels[tau]
        if pred_at[tau] == target:
            t = tau
            while t > tau - max_lead and pred_at[t - 1] == target:
                t -= 1
            delays.append(float(t - tau))
            continue
        found = np.nan
        for t in range(tau + 1, min(tau + max_lag, len(labels) - hold)):
            if np.all(pred_at[t : t + hold] == target):
                found = float(t - tau)
                break
        delays.append(found)
    return delays


def regression_metrics(pred_n: np.ndarray, true_n: np.ndarray, persist_n: np.ndarray) -> dict:
    """All inputs in physical units, shape [N, 6]; metrics on the 3 force channels."""
    p, t, q = pred_n[:, :3], true_n[:, :3], persist_n[:, :3]
    mse = float(((p - t) ** 2).mean())
    mse_persist = float(((q - t) ** 2).mean())
    return {
        "mse_N2": mse,
        "mae_N": float(np.abs(p - t).mean()),
        "r2": float(r2_score(t, p)),
        "mse_persistence_N2": mse_persist,
        "skill_vs_persistence": 1.0 - mse / max(mse_persist, 1e-12),
    }
