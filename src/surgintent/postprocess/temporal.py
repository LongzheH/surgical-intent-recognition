"""Causal temporal decision smoothing (usable online, sample by sample)."""
from __future__ import annotations

import numpy as np


def causal_prob_average(probs: np.ndarray, k: int) -> np.ndarray:
    """Average class probabilities over the last ``k`` predictions."""
    if k <= 1:
        return probs
    c = np.cumsum(np.vstack([np.zeros((1, probs.shape[1])), probs]), axis=0)
    idx = np.arange(1, len(probs) + 1)
    lo = np.maximum(idx - k, 0)
    return (c[idx] - c[lo]) / (idx - lo)[:, None]


class Debouncer:
    """Switch the output only after ``n`` consecutive identical raw decisions.

    Used by the robot controller ("5 equal frames before moving"); it trades
    ``n-1`` frames of latency for far fewer spurious robot commands.
    """

    def __init__(self, n: int = 5, initial: int = 0):
        self.n, self.out, self.cand, self.count = n, initial, initial, 0

    def __call__(self, y: int) -> int:
        if y == self.cand:
            self.count += 1
        else:
            self.cand, self.count = y, 1
        if self.count >= self.n:
            self.out = self.cand
        return self.out


def debounce_sequence(pred: np.ndarray, n: int) -> np.ndarray:
    d = Debouncer(n, int(pred[0]) if len(pred) else 0)
    return np.array([d(int(p)) for p in pred], dtype=np.int64)


def count_switches(pred: np.ndarray) -> int:
    """Number of decision changes – a proxy for jerky robot commands."""
    return int((np.diff(pred) != 0).sum())
