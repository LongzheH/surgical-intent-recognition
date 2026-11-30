"""Baselines trained under exactly the same protocol as the proposed model.

Every model maps ``[B, W, 6] -> (reg [B, 6], logits [B, C])`` and uses the same
residual regression head, so differences come from the sequence encoder only.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..constants import LABEL_FORCE_THRESHOLD
from .layers import CausalConv1d, PositionalEncoding


class _Heads(nn.Module):
    def __init__(self, d, num_classes=7, out_size=6, dropout=0.2):
        super().__init__()
        self.out_size = out_size
        self.reg = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, out_size))
        self.cls = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, num_classes))

    def forward(self, z, src):
        return self.reg(z) + src[:, -1, : self.out_size], self.cls(z)


class MLPNet(nn.Module):
    def __init__(self, window, input_size=6, hidden_dim=256, num_classes=7, dropout=0.2):
        super().__init__()
        self.body = nn.Sequential(nn.Flatten(), nn.Linear(window * input_size, hidden_dim), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.heads = _Heads(hidden_dim, num_classes, 6, dropout)

    def forward(self, src):
        return self.heads(self.body(src), src)


class TCNNet(nn.Module):
    """Causal dilated temporal convolution network (Bai et al., 2018)."""

    def __init__(self, input_size=6, hidden_dim=64, levels=4, kernel=3, num_classes=7, dropout=0.2):
        super().__init__()
        layers, c = [], input_size
        for i in range(levels):
            layers.append(_TCNBlock(c, hidden_dim, kernel, 2**i, dropout))
            c = hidden_dim
        self.net = nn.Sequential(*layers)
        self.heads = _Heads(hidden_dim, num_classes, 6, dropout)

    def forward(self, src):
        h = self.net(src.transpose(1, 2))[:, :, -1]
        return self.heads(h, src)


class _TCNBlock(nn.Module):
    def __init__(self, cin, cout, k, dil, dropout):
        super().__init__()
        self.c1, self.c2 = CausalConv1d(cin, cout, k, dil), CausalConv1d(cout, cout, k, dil)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.drop(torch.relu(self.c1(x)))
        h = self.drop(torch.relu(self.c2(h)))
        return torch.relu(h + self.skip(x))


class LSTMNet(nn.Module):
    def __init__(self, input_size=6, hidden_dim=128, num_layers=2, bidirectional=False, num_classes=7, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_dim, num_layers, batch_first=True,
                            bidirectional=bidirectional, dropout=dropout if num_layers > 1 else 0)
        d = hidden_dim * (2 if bidirectional else 1)
        self.bidirectional = bidirectional
        self.heads = _Heads(d, num_classes, 6, dropout)

    def forward(self, src):
        _, (hn, _) = self.lstm(src)
        z = torch.cat((hn[-2], hn[-1]), 1) if self.bidirectional else hn[-1]
        return self.heads(z, src)


class TransformerNet(nn.Module):
    def __init__(self, input_size=6, hidden_dim=128, num_layers=2, nhead=4, num_classes=7, dropout=0.2):
        super().__init__()
        self.proj = nn.Linear(input_size, hidden_dim)
        self.pe = PositionalEncoding(hidden_dim)
        self.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(hidden_dim, nhead, 4 * hidden_dim, dropout, batch_first=True, norm_first=True),
            num_layers,
        )
        self.heads = _Heads(hidden_dim, num_classes, 6, dropout)

    def forward(self, src):
        return self.heads(self.enc(self.pe(self.proj(src))).mean(1), src)


# ---------------------------------------------------------------- non-learned
def rule_predict(forces: np.ndarray, threshold: float = LABEL_FORCE_THRESHOLD) -> np.ndarray:
    """Dominant-axis rule on the *current* frame (raw Newtons).

    This reproduces the rule that generated the STOP labels, so on horizon 0 it
    is an upper-bound-style reference rather than a real competitor.
    """
    f = forces[:, :3]
    ax = np.abs(f).argmax(1)
    positive = f[np.arange(len(f)), ax] > 0
    # label ids: X- 1, X+ 2, Y- 3, Y+ 4, Z- 5, Z+ 6  ->  1 + 2*axis + positive
    pred = (1 + 2 * ax + positive).astype(np.int64)
    pred[np.abs(f).max(1) < threshold] = 0
    return pred
