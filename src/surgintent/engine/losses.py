import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..constants import NUM_CLASSES


def balanced_class_weights(labels: np.ndarray, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """w_c = N / (C * N_c); classes absent from training get weight 1."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    w = np.where(counts > 0, counts.sum() / (num_classes * np.maximum(counts, 1)), 1.0)
    return torch.tensor(w, dtype=torch.float32)


class MultiTaskLoss(nn.Module):
    """Joint loss for intent classification + force forecasting.

    ``mode="fixed"``       L = w_cls·CE + w_reg·SmoothL1        (fixed weights)
    ``mode="uncertainty"`` homoscedastic uncertainty weighting (Kendall et al., CVPR 2018):
                           L = e^{-s_c}·CE + s_c + ½(e^{-s_r}·SmoothL1 + s_r)
    which learns the task balance instead of hand-tuning ``alpha``.
    """

    def __init__(self, class_weights=None, mode="uncertainty", w_cls=1.0, w_reg=1.0, label_smoothing=0.0):
        super().__init__()
        self.mode, self.w_cls, self.w_reg = mode, w_cls, w_reg
        self.label_smoothing = label_smoothing
        self.register_buffer("cw", class_weights if class_weights is not None else torch.ones(NUM_CLASSES))
        if mode == "uncertainty":
            self.log_vars = nn.Parameter(torch.zeros(2))

    def forward(self, reg, logits, y_reg, y_cls):
        ce = F.cross_entropy(logits.float(), y_cls, weight=self.cw, label_smoothing=self.label_smoothing)
        sl1 = F.smooth_l1_loss(reg.float(), y_reg, beta=0.05)
        if self.mode == "uncertainty":
            s_c, s_r = self.log_vars[0], self.log_vars[1]
            loss = torch.exp(-s_c) * ce + s_c + 0.5 * (torch.exp(-s_r) * sl1 + s_r)
        else:
            loss = self.w_cls * ce + self.w_reg * sl1
        return loss, {"ce": ce.detach(), "reg": sl1.detach()}
