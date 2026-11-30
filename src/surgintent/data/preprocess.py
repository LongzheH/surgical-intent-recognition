"""Stateless / serialisable preprocessing shared by training and deployment.

A single :class:`Preprocessor` object is fitted on the training split, stored
inside every checkpoint, and re-used verbatim by the streaming predictor, so
training and deployment can never see differently normalised inputs.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

# Physical scale (N, N·m) that maps typical hand-guiding forces to ~[-1, 1].
DEFAULT_FIXED_SCALE = [2.0, 2.0, 2.0, 0.5, 0.5, 0.5]


def causal_median_filter(x: np.ndarray, kernel: int) -> np.ndarray:
    """Median over the current and the ``kernel-1`` previous frames (edge-replicated).

    Causal, so the exact same operation can be applied sample-by-sample online.
    """
    if kernel <= 1:
        return x.astype(np.float32, copy=True)
    pad = np.concatenate([np.repeat(x[:1], kernel - 1, axis=0), x], axis=0)
    win = np.lib.stride_tricks.sliding_window_view(pad, kernel, axis=0)  # [T, C, k]
    return np.median(win, axis=-1).astype(np.float32)


@dataclass
class Preprocessor:
    scaler: str = "fixed"  # "fixed" | "standard" | "minmax"
    median_kernel: int = 3
    center: list[float] = field(default_factory=lambda: [0.0] * 6)
    scale: list[float] = field(default_factory=lambda: list(DEFAULT_FIXED_SCALE))

    # ------------------------------------------------------------------ fit
    def fit(self, forces: np.ndarray) -> "Preprocessor":
        if self.scaler == "fixed":
            self.center = [0.0] * 6
            self.scale = list(DEFAULT_FIXED_SCALE)
        elif self.scaler == "standard":
            self.center = forces.mean(0).tolist()
            self.scale = (forces.std(0) + 1e-6).tolist()
        elif self.scaler == "minmax":  # maps the training range to [-1, 1]
            lo, hi = forces.min(0), forces.max(0)
            self.center = ((hi + lo) / 2).tolist()
            self.scale = ((hi - lo) / 2 + 1e-9).tolist()
        else:
            raise ValueError(f"unknown scaler {self.scaler}")
        return self

    # ------------------------------------------------------------ transform
    def normalize(self, forces: np.ndarray) -> np.ndarray:
        c = np.asarray(self.center, dtype=np.float32)
        s = np.asarray(self.scale, dtype=np.float32)
        return ((forces - c) / s).astype(np.float32)

    def denormalize(self, x: np.ndarray) -> np.ndarray:
        c = np.asarray(self.center, dtype=np.float32)
        s = np.asarray(self.scale, dtype=np.float32)
        return x * s + c

    def transform_stream(self, forces: np.ndarray) -> np.ndarray:
        """Full offline transform of one recording: causal median -> normalise."""
        return self.normalize(causal_median_filter(forces, self.median_kernel))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Preprocessor":
        return cls(**d)
