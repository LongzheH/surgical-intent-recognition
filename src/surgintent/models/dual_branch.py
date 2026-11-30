"""Dual-branch multi-task networks.

``DualBranchNet`` – plain dual-branch baseline: a Bi-LSTM classification
branch and an LSTM→Transformer regression branch that only share the input
projection.

``DualBranchFusionNet`` – the proposed model. Design choices (each covered by
an ablation in ``scripts/benchmark.py --suite ablation``):

1. **Cross-task feature sharing.** The classifier consumes a *gated fusion* of
   the Bi-LSTM state and the attention-pooled Transformer features, so the
   force-forecasting task shapes the representation used for intent.
2. **Causal convolutional stem** extracts local force-rate features before the
   recurrent/attention layers (useful for anticipating force onsets).
3. **LayerNorm instead of BatchNorm** – BatchNorm statistics are unreliable for
   batch-size-1 streaming inference and under amplitude shift.
4. **Right-sized Transformer** (FFN 4·d instead of PyTorch's default 2048).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .layers import AttentionPool, CausalConv1d, PositionalEncoding


class DualBranchNet(nn.Module):
    def __init__(self, input_size=6, hidden_dim=128, transformer_layers=1, nhead=2, dropout=0.5,
                 num_classes=7, dim_feedforward=2048):
        super().__init__()
        self.input_proj = nn.Linear(input_size, hidden_dim)
        self.pos_encoder = PositionalEncoding(hidden_dim)
        self.lstm_reg = nn.LSTM(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.transformer_reg = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(hidden_dim, nhead, dim_feedforward=dim_feedforward,
                                       dropout=dropout, batch_first=True),
            num_layers=transformer_layers,
        )
        self.fc_reg = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.2))
        self.decoder_reg = nn.Linear(hidden_dim, input_size)
        self.lstm_cls = nn.LSTM(hidden_dim, hidden_dim, num_layers=1, batch_first=True, bidirectional=True)
        self.bn_cls = nn.BatchNorm1d(hidden_dim * 2)
        self.dropout_cls = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, src):
        x = self.pos_encoder(self.input_proj(src))
        r, _ = self.lstm_reg(x)
        r = self.transformer_reg(r).mean(1)
        reg = self.decoder_reg(self.fc_reg(r)) + src[:, -1, :]  # residual on last frame
        _, (hn, _) = self.lstm_cls(x)
        c = torch.cat((hn[-2], hn[-1]), dim=1)
        logits = self.classifier(self.dropout_cls(self.bn_cls(c)))
        return reg, logits


class DualBranchFusionNet(nn.Module):
    def __init__(self, input_size=6, hidden_dim=128, transformer_layers=2, nhead=4, dropout=0.2,
                 num_classes=7, conv_kernel=5, use_fusion=True, use_conv_stem=True, use_transformer=True,
                 out_size=6, num_aux=0):
        super().__init__()
        d = hidden_dim
        # optional auxiliary heads predicting the intent at future horizons (training-time only)
        self.num_aux, self.num_classes = num_aux, num_classes
        self.aux_logits = None
        self.out_size = out_size
        self.use_fusion, self.use_conv_stem, self.use_transformer = use_fusion, use_conv_stem, use_transformer
        self.input_proj = nn.Linear(input_size, d)
        if use_conv_stem:
            self.conv = CausalConv1d(d, d, conv_kernel)
            self.conv_norm = nn.LayerNorm(d)
        self.pos_encoder = PositionalEncoding(d)

        # temporal (classification) branch
        self.bilstm = nn.LSTM(d, d // 2, batch_first=True, bidirectional=True)
        # global-context (regression) branch
        self.lstm_reg = nn.LSTM(d, d, batch_first=True)
        if use_transformer:
            self.transformer = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d, nhead, dim_feedforward=4 * d, dropout=dropout,
                                           batch_first=True, norm_first=True),
                num_layers=transformer_layers,
            )
        self.pool = AttentionPool(d)

        # heads
        self.reg_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout),
                                      nn.Linear(d, out_size))
        if use_fusion:
            self.gate = nn.Sequential(nn.Linear(2 * d, d), nn.Sigmoid())
        self.cls_head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(dropout), nn.Linear(d, num_classes))
        if num_aux:
            self.aux_head = nn.Sequential(nn.LayerNorm(2 * d), nn.Dropout(dropout), nn.Linear(2 * d, num_aux * num_classes))

    def forward(self, src):
        h = self.input_proj(src)
        if self.use_conv_stem:
            h = self.conv_norm(h + torch.relu(self.conv(h.transpose(1, 2)).transpose(1, 2)))
        h = self.pos_encoder(h)

        _, (hn, _) = self.bilstm(h)
        z_t = torch.cat((hn[-2], hn[-1]), dim=1)  # [B, d]

        g, _ = self.lstm_reg(h)
        if self.use_transformer:
            g = self.transformer(g)
        z_g = self.pool(g)  # [B, d]

        reg = self.reg_head(z_g) + src[:, -1, : self.out_size]
        if self.use_fusion:
            a = self.gate(torch.cat([z_t, z_g], 1))
            z = a * z_t + (1 - a) * z_g
        else:
            z = z_t
        if self.num_aux and self.training:
            self.aux_logits = self.aux_head(torch.cat([z, z_g], 1)).view(-1, self.num_aux, self.num_classes)
        return reg, self.cls_head(z)
