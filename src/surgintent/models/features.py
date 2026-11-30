"""Physics-informed input features computed *inside* the network (so the data
pipeline, checkpoint format and streaming predictor stay unchanged).

All features are causal / per-frame functions of the normalised window
``x`` ([B, W, 6], fixed physical scaling: force = x * force_scale N).

* ``raw``     – the 6 normalised channels (always first, so ``out[..., :6] == x``)
* ``dir``     – smooth unit force direction  F / sqrt(|F|² + ε²)      (3)
* ``logmag``  – log(1 + |F|)                                           (1)
* ``rule``    – one-hot of the dominant-axis / 0.5 N rule per frame    (7)
* ``diff``    – first difference x_t − x_{t−1} (force rate), ×10       (6)
* ``winnorm`` – force divided by the window's mean |F|, + log scale    (4)

``dir``/``winnorm`` are amplitude invariant (targets the session shift);
``rule`` injects the labelling prior so the network only has to learn the
residual between "dominant axis" and "operator intent".
"""
from __future__ import annotations

import torch
import torch.nn as nn

DIMS = {"raw": 6, "dir": 3, "logmag": 1, "rule": 7, "diff": 6, "winnorm": 4}


class FeatureLift(nn.Module):
    def __init__(self, features=("raw",), force_scale: float = 2.0, eps_n: float = 0.1, threshold_n: float = 0.5,
                 rule_dropout: float = 0.0):
        super().__init__()
        # probability of hiding the rule one-hot for a whole training window, so the network cannot
        # rely on the rule alone (counteracts session-specific "override the rule" shortcuts)
        self.rule_dropout = rule_dropout
        features = list(features)
        if features[0] != "raw":
            features = ["raw"] + [f for f in features if f != "raw"]
        for f in features:
            if f not in DIMS:
                raise KeyError(f"unknown feature {f!r}; choose from {sorted(DIMS)}")
        self.features = features
        self.out_dim = sum(DIMS[f] for f in features)
        self.s, self.eps, self.thr = force_scale, eps_n, threshold_n

    def forward(self, x):
        f = x[..., :3] * self.s  # Newtons
        mag = torch.sqrt((f * f).sum(-1, keepdim=True) + 1e-12)
        out = []
        for name in self.features:
            if name == "raw":
                out.append(x)
            elif name == "dir":
                out.append(f / torch.sqrt(mag * mag + self.eps ** 2))
            elif name == "logmag":
                out.append(torch.log1p(mag))
            elif name == "rule":
                a = f.abs()
                ax = a.argmax(-1)
                pos = torch.gather(f, -1, ax.unsqueeze(-1)).squeeze(-1) > 0
                lab = 1 + 2 * ax + pos.long()
                lab = torch.where(a.amax(-1) < self.thr, torch.zeros_like(lab), lab)
                oh = nn.functional.one_hot(lab, 7).to(x.dtype)
                if self.training and self.rule_dropout > 0:
                    keep = (torch.rand(oh.shape[0], 1, 1, device=oh.device) >= self.rule_dropout).to(oh.dtype)
                    oh = oh * keep
                out.append(oh)
            elif name == "diff":
                d = torch.diff(x, dim=1, prepend=x[:, :1])
                out.append(d * 10.0)
            elif name == "winnorm":
                scale = mag.mean(1, keepdim=True) + self.eps
                out.append(torch.cat([f / scale, torch.log(scale).expand_as(mag)], -1))
        return torch.cat(out, -1)


class LiftedModel(nn.Module):
    """Wrap any registry model: ``inner`` sees the lifted features, regression
    residual still refers to the raw last frame (first 6 lifted channels)."""

    def __init__(self, inner: nn.Module, lift: FeatureLift):
        super().__init__()
        self.lift, self.inner = lift, inner

    def forward(self, src):
        return self.inner(self.lift(src))
