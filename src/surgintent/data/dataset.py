"""GPU-resident sliding-window dataset with label-preserving augmentation.

Each sample is a window ``x[t-W+1 : t+1]`` (causal, only past data) with
targets

* ``cls``  – intent label at ``t + horizon`` (``horizon > 0`` = *early* prediction)
* ``reg``  – normalised 6-D wrench at ``t + max(horizon, 1)`` (force forecasting)

All recordings are concatenated into one tensor and windows are gathered by
index arithmetic, which is ~50x faster than a Python ``Dataset`` for this
small-feature/high-rate data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .io import Recording
from .preprocess import Preprocessor


@dataclass
class AugmentConfig:
    enabled: bool = True
    # log-uniform gain applied only to windows that are active end-to-end, so the
    # STOP/active semantics of the 0.5 N labelling threshold are never violated.
    gain_max: float = 6.0
    gain_prob: float = 0.5
    noise_std: float = 0.01
    bias_std: float = 0.02


class WindowDataset:
    def __init__(
        self,
        recs: list[Recording],
        pre: Preprocessor,
        window: int,
        horizon: int = 0,
        stride: int = 1,
        device: str | torch.device = "cpu",
        aux_horizons: tuple[int, ...] = (),
    ):
        self.window, self.horizon = window, horizon
        # auxiliary targets: intent at t + h for each h (ignore_index -100 past the recording end),
        # so adding them never changes the set of evaluated windows
        self.aux_horizons = tuple(int(h) for h in aux_horizons)
        self.reg_offset = max(horizon, 1)
        xs, ys, raws, starts, rec_ids, ends = [], [], [], [], [], []
        offset = 0
        self.offsets = []
        for k, r in enumerate(recs):
            xs.append(pre.transform_stream(r.forces))
            raws.append(r.forces)
            ys.append(r.labels)
            T = len(r)
            # t is the index of the last frame in the window
            t = np.arange(window - 1, T - self.reg_offset, stride)
            starts.append(t + offset)
            rec_ids.append(np.full(len(t), k))
            ends.append(np.full(T, offset + T - 1))
            self.offsets.append(offset)
            offset += T
        self.recs = recs
        self.sample_rec = np.concatenate(rec_ids)
        self.x = torch.from_numpy(np.concatenate(xs)).to(device)
        self.raw = torch.from_numpy(np.concatenate(raws)).to(device)
        self.y = torch.from_numpy(np.concatenate(ys)).to(device)
        self.t = torch.from_numpy(np.concatenate(starts)).to(device)
        self.rec_end = torch.from_numpy(np.concatenate(ends)).to(device)
        self.active = self.y != 0
        self.device = device
        self._ar = torch.arange(-window + 1, 1, device=device)

    def __len__(self) -> int:
        return len(self.t)

    @property
    def labels(self) -> torch.Tensor:
        return self.y[self.t + self.horizon]

    def gather(self, idx: torch.Tensor):
        t = self.t[idx]
        win_idx = t[:, None] + self._ar[None]  # [B, W]
        x = self.x[win_idx]  # [B, W, 6]
        y_cls = self.y[t + self.horizon]
        y_reg = self.x[t + self.reg_offset]
        last_raw = self.raw[t]
        win_active = self.active[win_idx].all(1)
        return x, y_cls, y_reg, last_raw, win_active

    def aux_labels(self, idx: torch.Tensor) -> torch.Tensor | None:
        if not self.aux_horizons:
            return None
        t = self.t[idx]
        end = self.rec_end[t]
        out = []
        for h in self.aux_horizons:
            j = t + h
            out.append(torch.where(j <= end, self.y[torch.minimum(j, end)], torch.full_like(j, -100)))
        return torch.stack(out, 1)  # [B, A]

    def batches(self, batch_size: int, shuffle: bool, aug: AugmentConfig | None = None, generator=None):
        n = len(self)
        order = torch.randperm(n, device=self.device, generator=generator) if shuffle else torch.arange(n, device=self.device)
        for i in range(0, n, batch_size):
            idx = order[i : i + batch_size]
            x, y_cls, y_reg, last_raw, win_active = self.gather(idx)
            if aug is not None and aug.enabled:
                x, y_reg = augment(x, y_reg, win_active & (y_cls != 0), aug, generator)
            yield x, y_cls, y_reg, last_raw, self.aux_labels(idx)


def augment(x, y_reg, gain_mask, cfg: AugmentConfig, generator=None):
    B = x.shape[0]
    dev = x.device
    # 1) amplitude gain: simulates operators pushing harder than in the training session
    if cfg.gain_max > 1.0:
        u = torch.rand(B, device=dev, generator=generator)
        gain = torch.exp(u * np.log(cfg.gain_max))
        apply = gain_mask & (torch.rand(B, device=dev, generator=generator) < cfg.gain_prob)
        gain = torch.where(apply, gain, torch.ones_like(gain))[:, None, None]
        x = x * gain
        y_reg = y_reg * gain[:, 0]
    # 2) sensor bias drift (residual zero-offset after calibration)
    if cfg.bias_std > 0:
        bias = torch.randn(B, 1, x.shape[-1], device=dev, generator=generator) * cfg.bias_std
        x = x + bias
        y_reg = y_reg + bias[:, 0]
    # 3) white measurement noise
    if cfg.noise_std > 0:
        x = x + torch.randn(x.shape, device=dev, generator=generator) * cfg.noise_std
    return x, y_reg
