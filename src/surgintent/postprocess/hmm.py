"""Causal HMM forward filtering over the network's per-frame class probabilities.

Intents persist for hundreds of frames at 1 kHz and direction changes go
through STOP. The forward recursion

    alpha_t ∝ (Aᵀ alpha_{t-1}) ⊙ p_t^γ

combines this transition prior ``A`` with the classifier output ``p_t`` (used as
a scaled likelihood). Decisions are ``argmax alpha_t`` – causal, O(C²) per
frame, usable online.
"""
from __future__ import annotations

import numpy as np

from ..constants import NUM_CLASSES, STOP


def transition_matrix(stay: float, direct_switch: float = 0.05, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """``stay``: P(keep intent). Leaving STOP goes uniformly to a direction; leaving a
    direction goes to STOP, except a fraction ``direct_switch`` to another direction."""
    C = num_classes
    A = np.zeros((C, C))
    A[STOP, STOP] = stay
    A[STOP, 1:] = (1 - stay) / (C - 1)
    for c in range(1, C):
        A[c, c] = stay
        A[c, STOP] = (1 - stay) * (1 - direct_switch)
        others = [k for k in range(1, C) if k != c]
        A[c, others] = (1 - stay) * direct_switch / len(others)
    return A


class HMMFilter:
    def __init__(self, stay: float = 0.99, gamma: float = 1.0, direct_switch: float = 0.05):
        self.A = transition_matrix(stay, direct_switch)
        self.gamma = gamma
        self.alpha = None

    def reset(self):
        self.alpha = None

    def __call__(self, p: np.ndarray) -> int:
        lik = np.clip(p, 1e-6, 1.0) ** self.gamma
        prior = lik if self.alpha is None else self.alpha @ self.A
        a = prior * lik if self.alpha is not None else lik
        self.alpha = a / a.sum()
        return int(self.alpha.argmax())


def hmm_decode(probs: np.ndarray, stay: float = 0.99, gamma: float = 1.0, direct_switch: float = 0.05) -> np.ndarray:
    f = HMMFilter(stay, gamma, direct_switch)
    return np.array([f(p) for p in probs], dtype=np.int64)
