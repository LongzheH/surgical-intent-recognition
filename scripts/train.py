"""Train one model and evaluate it on the held-out recording session.

    python scripts/train.py --config configs/models/dualbranch_fusion.yaml --seed 0
    python scripts/train.py --config configs/default.yaml --set data.horizon=50 model.hidden_dim=64
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from surgintent.data.dataset import AugmentConfig, WindowDataset  # noqa: E402
from surgintent.data.io import kfold_split, load_session, split_by_recording  # noqa: E402
from surgintent.data.preprocess import Preprocessor  # noqa: E402
from surgintent.engine.evaluate import evaluate_model, evaluate_predictions  # noqa: E402
from surgintent.engine.trainer import TrainConfig, save_checkpoint, train  # noqa: E402
from surgintent.models import build_model, count_parameters, rule_predict  # noqa: E402
from surgintent.utils.config import load_config  # noqa: E402
from surgintent.utils.misc import get_device, save_json, seed_everything  # noqa: E402


def split_recordings(cfg):
    """Return (train, val, test) recordings for the configured protocol.

    * ``cv``            – pool all sessions, recording-level stratified k-fold (main benchmark)
    * ``cross_session`` – train on ``train_root``, test on ``test_root`` (domain-shift stress test)
    """
    d = cfg["data"]
    if d.get("protocol", "cv") == "cv":
        pool = sum((load_session(ROOT / r) for r in d["roots"]), [])
        train_pool, test = kfold_split(pool, d["k_folds"], d["fold"], seed=d.get("split_seed", 0))
    else:
        train_pool, test = load_session(ROOT / d["train_root"]), load_session(ROOT / d["test_root"])
    # val_seed decouples the validation split from the training seed (defaults to the training seed)
    train_recs, val_recs = split_by_recording(train_pool, d["val_per_class"], seed=d.get("val_seed", cfg["seed"]))
    # data cleaning: drop recordings flagged by scripts/audit_labels.py from training/validation only,
    # AFTER splitting so that every fold keeps exactly the same test (and remaining val) recordings
    excl = set(d.get("exclude_train", []))
    if excl:
        key = lambda r: f"{r.session}/{r.folder}/{r.name}"  # noqa: E731
        train_recs = [r for r in train_recs if key(r) not in excl]
        val_recs = [r for r in val_recs if key(r) not in excl]
    return train_recs, val_recs, test


def build_datasets(cfg, device):
    d = cfg["data"]
    train_recs, val_recs, test_recs = split_recordings(cfg)
    pre = Preprocessor(**d["preprocess"]).fit(np.concatenate([r.forces for r in train_recs]))
    aux = tuple(d.get("aux_horizons", ()))
    mk = lambda recs, s, a=(): WindowDataset(recs, pre, d["window"], d["horizon"], s, device, a)  # noqa: E731
    return pre, mk(train_recs, d["train_stride"], aux), mk(val_recs, d["val_stride"]), mk(test_recs, d["test_stride"])


def run(cfg: dict, out_dir: Path) -> dict:
    seed_everything(cfg["seed"])
    device = get_device(cfg.get("device", "auto"))
    if device.type == "cuda":  # several workers share one 8 GB laptop GPU: never spill into shared memory
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get("SURGINTENT_GPU_FRACTION", "0.4")))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    logf = open(out_dir / "train.log", "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")

    pre, tr, va, te = build_datasets(cfg, device)
    log(f"windows train={len(tr)} val={len(va)} test={len(te)} device={device}")
    if cfg["model"]["name"] == "rule":  # non-learned reference, same evaluation protocol
        y_pred = rule_predict(te.raw[te.t].cpu().numpy())
        test_metrics = evaluate_predictions(te, pre, y_pred, None)
        result = {"name": cfg["name"], "seed": cfg["seed"], "params": 0, "train_sec": 0.0, "test": test_metrics}
        log(f"TEST(rule) acc={test_metrics['acc']:.4f} macro_f1={test_metrics['macro_f1']:.4f}")
        save_json(result, out_dir / "metrics.json")
        return result
    model = build_model(cfg["model"], cfg["data"]["window"]).to(device)
    n_params = count_parameters(model)
    log(f"model={cfg['model']['name']} params={n_params:,}")

    t0 = time.time()
    tcfg = dict(cfg["train"])
    # teacher paths may contain {fold} so one suite definition serves every fold
    tcfg["distill_teachers"] = tuple(str(ROOT / p.format(fold=cfg["data"].get("fold", 0)))
                                     for p in tcfg.get("distill_teachers", ()))
    info = train(model, tr, va, TrainConfig(**tcfg), AugmentConfig(**cfg["augment"]), log=log)
    train_sec = time.time() - t0
    val_metrics, _ = evaluate_model(model, va, pre)
    result = {"name": cfg["name"], "seed": cfg["seed"], "params": n_params, "train_sec": train_sec,
              "best_val_macro_f1": info["best_val_macro_f1"], "val": val_metrics}
    log(f"VAL acc={val_metrics['acc']:.4f} macro_f1={val_metrics['macro_f1']:.4f} "
        f"transition_acc={val_metrics['transition_acc']:.4f}")
    test_metrics = None
    if cfg.get("eval_test", True):  # development runs set eval_test=false: the test fold is never touched
        test_metrics, _ = evaluate_model(model, te, pre)
        result["test"] = test_metrics
        log(f"TEST acc={test_metrics['acc']:.4f} macro_f1={test_metrics['macro_f1']:.4f} "
            f"transition_acc={test_metrics['transition_acc']:.4f} onset_delay={test_metrics['onset_delay_median']}")
    save_json(result, out_dir / "metrics.json")
    save_json(info["history"], out_dir / "history.json")
    save_checkpoint(out_dir / "model.pt", model.cpu(), cfg["model"], pre, cfg["data"], {"test": test_metrics})
    logf.close()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. data.horizon=50")
    a = ap.parse_args()
    cfg = load_config(ROOT / a.config, a.set)
    if a.seed is not None:
        cfg["seed"] = a.seed
    out = Path(a.out) if a.out else ROOT / "runs" / cfg["name"] / f"seed{cfg['seed']}"
    run(cfg, out)
    sys.stdout.flush()
    # cuDNN RNN teardown occasionally crashes the interpreter on Windows at exit
    # (0xC0000409) after all results are written; exit explicitly instead.
    os._exit(0)


if __name__ == "__main__":
    main()
