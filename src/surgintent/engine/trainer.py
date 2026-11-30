"""Training loop: AdamW + warmup-cosine, AMP (bf16), grad clipping, early stopping.

Model selection uses a *validation split carved from the training recordings*;
the test fold is never used for early stopping or checkpoint selection.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from ..data.dataset import AugmentConfig, WindowDataset
from ..data.preprocess import Preprocessor
from .evaluate import predict
from .losses import MultiTaskLoss, balanced_class_weights
from .metrics import classification_metrics


@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 1024
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_ratio: float = 0.05
    grad_clip: float = 1.0
    patience: int = 5
    amp: bool = True
    loss_mode: str = "uncertainty"
    w_cls: float = 1.0
    w_reg: float = 1.0
    label_smoothing: float = 0.05
    class_balance: bool = True
    aux_weight: float = 0.5   # weight of the auxiliary future-intent losses (if the model has aux heads)
    ema_decay: float = 0.0
    # knowledge distillation: average the softened predictions of these trained checkpoints
    distill_teachers: tuple = ()
    distill_temperature: float = 2.0
    distill_weight: float = 1.0   # >0: validate/keep an exponential moving average of the weights


def _lr_lambda(total, warmup):
    def f(step):
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        p = (step - warmup) / max(total - warmup, 1)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * p))
    return f


def _aux_logits(model):
    """Auxiliary future-intent logits [B, A, C] stored by the last forward pass, if any."""
    m = getattr(model, "inner", model)
    return getattr(m, "aux_logits", None)


def train(model, train_ds: WindowDataset, val_ds: WindowDataset, cfg: TrainConfig, aug: AugmentConfig,
          log=print) -> dict:
    dev = train_ds.device
    model.to(dev)
    cw = balanced_class_weights(train_ds.labels.cpu().numpy()) if cfg.class_balance else None
    crit = MultiTaskLoss(cw, cfg.loss_mode, cfg.w_cls, cfg.w_reg, cfg.label_smoothing).to(dev)
    params = list(model.parameters()) + list(crit.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(train_ds) / cfg.batch_size)
    total = steps_per_epoch * cfg.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(total, int(cfg.warmup_ratio * total)))
    amp_dtype = torch.bfloat16 if (cfg.amp and dev.type == "cuda") else None

    ema = None
    if cfg.ema_decay > 0:
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(cfg.ema_decay), use_buffers=True)
    teachers = []
    for p in cfg.distill_teachers:
        t_model, _, t_ck = load_checkpoint(p, dev)
        if t_ck["data_cfg"]["window"] != train_ds.window:
            raise ValueError(f"teacher {p} uses window {t_ck['data_cfg']['window']}, student {train_ds.window}")
        teachers.append(t_model.eval())
    if teachers:
        log(f"distilling from {len(teachers)} teacher(s), T={cfg.distill_temperature}")
    best, best_state, bad, history = -1.0, None, 0, []
    for ep in range(1, cfg.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y_cls, y_reg, _, y_aux in train_ds.batches(cfg.batch_size, shuffle=True, aug=aug):
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                reg, logits = model(x)
            loss, _ = crit(reg, logits, y_reg, y_cls)
            aux = _aux_logits(model)
            if aux is not None and y_aux is not None:
                aux_loss = sum(torch.nn.functional.cross_entropy(aux[:, k].float(), y_aux[:, k], ignore_index=-100,
                                                                 label_smoothing=cfg.label_smoothing)
                               for k in range(y_aux.shape[1])) / y_aux.shape[1]
                loss = loss + cfg.aux_weight * aux_loss
            if teachers:
                T = cfg.distill_temperature
                with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=amp_dtype,
                                                     enabled=amp_dtype is not None):
                    p_t = torch.stack([torch.softmax(tm(x)[1].float() / T, 1) for tm in teachers]).mean(0)
                kd = torch.nn.functional.kl_div(torch.log_softmax(logits.float() / T, 1), p_t, reduction="batchmean")
                loss = loss + cfg.distill_weight * T * T * kd
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            opt.step()
            sched.step()
            if ema is not None:
                ema.update_parameters(model)
            tot += loss.item() * len(x)
            n += len(x)
        eval_model = ema.module if ema is not None else model
        probs, _ = predict(eval_model, val_ds, amp_dtype=amp_dtype)
        m = classification_metrics(val_ds.labels.cpu().numpy(), probs.argmax(1))
        rec = {"epoch": ep, "train_loss": tot / n, "val_acc": m["acc"], "val_macro_f1": m["macro_f1"],
               "lr": sched.get_last_lr()[0], "sec": time.time() - t0}
        if cfg.loss_mode == "uncertainty":
            rec["task_weights"] = torch.exp(-crit.log_vars.detach()).cpu().tolist()
        history.append(rec)
        log(f"ep {ep:02d} loss {rec['train_loss']:.4f} val_acc {m['acc']:.4f} val_f1 {m['macro_f1']:.4f} "
            f"({rec['sec']:.1f}s)")
        if m["macro_f1"] > best:
            best, bad = m["macro_f1"], 0
            best_state = {k: v.detach().clone() for k, v in eval_model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                log(f"early stop at epoch {ep}")
                break
    model.load_state_dict(best_state)
    return {"history": history, "best_val_macro_f1": best}


def save_checkpoint(path, model, model_cfg: dict, pre: Preprocessor, data_cfg: dict, extra: dict | None = None):
    torch.save({"model_cfg": model_cfg, "state_dict": model.state_dict(), "preprocessor": pre.to_dict(),
                "data_cfg": data_cfg, "extra": extra or {}}, path)


def load_checkpoint(path, device="cpu"):
    from ..models import build_model

    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ck["model_cfg"], ck["data_cfg"]["window"])
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return model, Preprocessor.from_dict(ck["preprocessor"]), ck
