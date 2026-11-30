"""Sample-by-sample online predictor used on the robot.

Guarantees *bit-for-bit the same preprocessing as training* (it re-uses the
checkpoint's :class:`Preprocessor`), and consumes **every** sensor packet, so
the input statistics at run time match the 1 kHz training data exactly.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from ..constants import CLASS_NAMES
from ..engine.trainer import load_checkpoint
from ..postprocess import AbnormalVoter, ReclassifyConfig, State, reclassify


@dataclass
class IntentResult:
    label: int                 # coarse 7-class intent
    name: str
    confidence: float
    state: State               # fine 12-state intent after physics-guided re-classification
    force_forecast: np.ndarray  # predicted next wrench (N, N·m)
    latency_ms: float


class ZeroOffsetCalibrator:
    """Average the first ``n`` samples (hands off the handle) as sensor bias."""

    def __init__(self, n: int = 1000):
        self.n, self.buf, self.offset = n, [], None

    @property
    def done(self) -> bool:
        return self.offset is not None

    def __call__(self, sample: np.ndarray) -> np.ndarray | None:
        if self.offset is None:
            self.buf.append(np.asarray(sample, dtype=np.float32))
            if len(self.buf) >= self.n:
                self.offset = np.mean(self.buf, axis=0)
            return None
        return np.asarray(sample, dtype=np.float32) - self.offset


class StreamingIntentPredictor:
    def __init__(self, ckpt_path: str, device: str = "cpu", torchscript: bool = True,
                 reclass_cfg: ReclassifyConfig = ReclassifyConfig(), vote_n: int = 10, decision_every: int = 1):
        """``decision_every=k`` runs the network on every k-th packet (e.g. k=5 -> 200 Hz decisions)
        while still feeding *every* 1 kHz packet into the window, so the input
        statistics stay identical to training."""
        self.decision_every, self._n, self._last = max(decision_every, 1), 0, None
        self.model, self.pre, ck = load_checkpoint(ckpt_path, device)
        self.window = ck["data_cfg"]["window"]
        self.device = torch.device(device)
        if torchscript:
            try:
                self.model = torch.jit.trace(self.model, torch.zeros(1, self.window, 6, device=self.device),
                                             check_trace=False)
            except Exception:  # pragma: no cover - fall back to eager
                pass
        self.k = self.pre.median_kernel
        self.raw = deque(maxlen=max(self.k, 1))
        self.win = deque(maxlen=self.window)
        self.reclass_cfg, self.voter = reclass_cfg, AbnormalVoter(vote_n)

    def reset(self):
        self.raw.clear()
        self.win.clear()
        self._n, self._last = 0, None

    def _filtered(self, sample: np.ndarray) -> np.ndarray:
        if not self.raw:  # edge-replicate like Preprocessor.transform_stream
            self.raw.extend([sample] * (self.raw.maxlen - 1))
        self.raw.append(sample)
        return np.median(np.stack(self.raw), axis=0) if self.k > 1 else sample

    @torch.no_grad()
    def update(self, sample) -> IntentResult | None:
        t0 = time.perf_counter()
        sample = np.asarray(sample, dtype=np.float32)
        self.win.append(self.pre.normalize(self._filtered(sample)[None])[0])
        if len(self.win) < self.window:
            return None
        self._n += 1
        if self._last is not None and self._n % self.decision_every:
            return self._last  # window updated with every packet, network run every k-th
        x = torch.from_numpy(np.stack(self.win)).unsqueeze(0).to(self.device)
        reg, logits = self.model(x)
        p = torch.softmax(logits, 1)[0].cpu().numpy()
        label = int(p.argmax())
        state = self.voter(reclassify(label, sample[:3], self.reclass_cfg))
        forecast = self.pre.denormalize(reg[0].cpu().numpy())
        self._last = IntentResult(label, CLASS_NAMES[label], float(p[label]), state, forecast,
                                  (time.perf_counter() - t0) * 1e3)
        return self._last
