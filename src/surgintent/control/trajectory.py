"""Force-driven trajectory following along a planned path.

A cubic B-spline through way-points is resampled uniformly by arc length. The
operator's force is projected on the local path tangent; once the moving
average of that projection exceeds a threshold the servo target advances
along the path, filtered by an exponential smoother to avoid jerks. Releasing
the handle (or an ABNORMAL state) freezes the arm on the path.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import make_interp_spline


def plan_bspline_path(waypoints: np.ndarray, n: int = 1000, k: int = 3) -> np.ndarray:
    """Return ``n`` points equally spaced in arc length on a B-spline through ``waypoints``."""
    wp = np.asarray(waypoints, dtype=float)
    u = np.arange(len(wp))
    spl = make_interp_spline(u, wp, k=min(k, len(wp) - 1))
    dense = spl(np.linspace(0, u[-1], 20 * n))
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))])
    target = np.linspace(0, s[-1], n)
    return np.stack([np.interp(target, s, dense[:, i]) for i in range(wp.shape[1])], axis=1)


def path_tangents(path: np.ndarray) -> np.ndarray:
    d = np.gradient(path, axis=0)
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)


@dataclass
class FollowerConfig:
    push_threshold: float = 1.0   # N along the tangent needed to advance
    avg_window: int = 5
    smooth_alpha: float = 0.8     # weight on the previous target
    step: int = 1                 # path indices advanced per control tick


class ForceGuidedFollower:
    def __init__(self, path: np.ndarray, cfg: FollowerConfig = FollowerConfig()):
        self.path, self.tan, self.cfg = path, path_tangents(path), cfg
        self.idx, self.hist = 0, deque(maxlen=cfg.avg_window)
        self.target = path[0].copy()

    @property
    def finished(self) -> bool:
        return self.idx >= len(self.path) - 1

    def __call__(self, force_xyz, allowed: bool = True) -> np.ndarray:
        """Update with one force sample; returns the smoothed servo target position."""
        proj = float(np.dot(np.asarray(force_xyz)[:3], self.tan[self.idx]))
        self.hist.append(proj)
        if allowed and np.mean(self.hist) > self.cfg.push_threshold and not self.finished:
            self.idx = min(self.idx + self.cfg.step, len(self.path) - 1)
        a = self.cfg.smooth_alpha
        self.target = a * self.target + (1 - a) * self.path[self.idx]
        return self.target

    def tracking_error(self, positions: np.ndarray) -> np.ndarray:
        """Distance of each executed position to the closest planned path point."""
        d = np.linalg.norm(positions[:, None, :] - self.path[None], axis=2)
        return d.min(1)
