"""Confidence calibration and selective prediction (inference only).

For each fold: fit a single temperature on the VALIDATION recordings (NLL), then
report on the TEST recordings
  * expected calibration error (ECE, 15 bins) before / after temperature scaling,
  * selective prediction: error rate among the frames the system acts on when
    decisions below a confidence threshold are treated as "hold position".
For a hand-guided surgical robot, refusing to move is the safe fallback, so a
model that knows when it is unsure is directly useful.

    python scripts/eval_calibration.py --runs runs/benchmark/fusion
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train import split_recordings  # noqa: E402

from surgintent.data.dataset import WindowDataset  # noqa: E402
from surgintent.engine.trainer import load_checkpoint  # noqa: E402
from surgintent.utils.config import load_config  # noqa: E402
from surgintent.utils.misc import save_json  # noqa: E402


@torch.no_grad()
def logits_of(model, ds, bs=2048):
    out = []
    for x, *_ in ds.batches(bs, shuffle=False):
        out.append(model(x)[1].float().cpu())
    return torch.cat(out)


def fit_temperature(logits: torch.Tensor, y: torch.Tensor) -> float:
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(logits / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp())


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/benchmark/fusion")
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    rows, curves = [], []
    thresholds = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    for f in a.folds:
        d = ROOT / a.runs / f"fold{f}"
        cfg = load_config(d / "config.yaml")
        _, val_recs, test_recs = split_recordings(cfg)
        model, pre, ck = load_checkpoint(d / "model.pt", a.device)
        dc = ck["data_cfg"]
        va = WindowDataset(val_recs, pre, dc["window"], dc["horizon"], dc.get("val_stride", 4), a.device)
        te = WindowDataset(test_recs, pre, dc["window"], dc["horizon"], 1, a.device)
        lv, yv = logits_of(model, va), va.labels.cpu()
        T = fit_temperature(lv, yv)  # fitted on validation only
        lt, yt = logits_of(model, te), te.labels.cpu().numpy()
        p_raw = torch.softmax(lt, 1).numpy()
        p_cal = torch.softmax(lt / T, 1).numpy()
        rows.append({"fold": f, "temperature": T, "ece_raw": ece(p_raw, yt) * 100, "ece_calibrated": ece(p_cal, yt) * 100,
                     "nll_raw": float(torch.nn.functional.cross_entropy(lt, torch.from_numpy(yt))),
                     "nll_calibrated": float(torch.nn.functional.cross_entropy(lt / T, torch.from_numpy(yt)))})
        conf, pred = p_cal.max(1), p_cal.argmax(1)
        for th in thresholds:
            act = conf >= th
            curves.append({"fold": f, "threshold": th, "coverage": act.mean() * 100,
                           "error_when_acting": (pred[act] != yt[act]).mean() * 100 if act.any() else 0.0})
        print(f"fold{f}: T={T:.2f} ECE {rows[-1]['ece_raw']:.2f}% -> {rows[-1]['ece_calibrated']:.2f}%", flush=True)
    df, cv = pd.DataFrame(rows), pd.DataFrame(curves)
    summary = df.drop(columns="fold").mean().round(3)
    curve = cv.groupby("threshold")[["coverage", "error_when_acting"]].mean().round(3)
    print(summary.to_string())
    print(curve.to_string())
    out = ROOT / "results"
    curve.to_csv(out / "selective_prediction.csv")
    save_json({"runs": a.runs, "per_fold": rows, "mean": summary.to_dict()}, out / "calibration.json")


if __name__ == "__main__":
    main()
