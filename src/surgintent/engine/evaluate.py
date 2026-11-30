from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from ..data.dataset import WindowDataset
from ..data.preprocess import Preprocessor
from .metrics import classification_metrics, distance_to_change, onset_delays, regression_metrics


@torch.no_grad()
def predict(model, ds: WindowDataset, batch_size: int = 2048, amp_dtype=None):
    model.eval()
    probs, regs = [], []
    for x, *_ in ds.batches(batch_size, shuffle=False):
        with torch.autocast(device_type=x.device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            reg, logits = model(x)
        probs.append(torch.softmax(logits.float(), 1).cpu())
        regs.append(reg.float().cpu())
    return torch.cat(probs).numpy(), torch.cat(regs).numpy()


def evaluate_predictions(ds: WindowDataset, pre: Preprocessor, y_pred: np.ndarray, reg_pred: np.ndarray | None,
                         transition_radius: int = 50) -> dict:
    t = ds.t.cpu().numpy()
    y_true = ds.labels.cpu().numpy()
    out = {"n": int(len(y_true)), **classification_metrics(y_true, y_pred)}

    # transition-region accuracy (around onsets / releases of the *target* frame)
    dist = np.empty(len(t), dtype=np.int64)
    delays = []
    for k, rec in enumerate(ds.recs):
        sel = ds.sample_rec == k
        local_t = t[sel] - ds.offsets[k]
        dist[sel] = distance_to_change(rec.labels)[np.minimum(local_t + ds.horizon, len(rec) - 1)]
        delays += onset_delays(local_t, y_pred[sel], rec.labels)
    near = dist <= transition_radius
    out["transition_acc"] = float((y_true[near] == y_pred[near]).mean()) if near.any() else float("nan")
    out["steady_acc"] = float((y_true[~near] == y_pred[~near]).mean())
    d = np.asarray(delays, dtype=float)
    out["onset_delay_median"] = float(np.nanmedian(d)) if np.isfinite(d).any() else float("nan")
    out["onset_delay_mean"] = float(np.nanmean(d)) if np.isfinite(d).any() else float("nan")
    out["onset_miss_rate"] = float(np.isnan(d).mean()) if len(d) else float("nan")

    if reg_pred is not None:
        true_n = pre.denormalize(ds.x[ds.t + ds.reg_offset].cpu().numpy())
        persist_n = pre.denormalize(ds.x[ds.t].cpu().numpy())
        out["regression"] = regression_metrics(pre.denormalize(reg_pred), true_n, persist_n)
    return out


def evaluate_model(model, ds: WindowDataset, pre: Preprocessor, postprocess: Callable | None = None,
                   amp_dtype=None, **kw) -> tuple[dict, np.ndarray]:
    probs, reg = predict(model, ds, amp_dtype=amp_dtype)
    y_pred = probs.argmax(1)
    if postprocess is not None:
        y_pred = postprocess(ds, probs, y_pred)
    return evaluate_predictions(ds, pre, y_pred, reg, **kw), probs
