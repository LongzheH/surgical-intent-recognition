"""Inference-only study of decision post-processing (no retraining).

For every CV fold of the proposed model, compare raw arg-max decisions with
causal probability averaging, a debouncer and physics-guided
re-classification. Besides accuracy we count decision switches per minute,
a proxy for jerky robot commands.

    python scripts/eval_postprocess.py --runs runs/raw_input/fusion_raw
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train import split_recordings  # noqa: E402

from surgintent.constants import SAMPLE_RATE_HZ  # noqa: E402
from surgintent.data.dataset import WindowDataset  # noqa: E402
from surgintent.engine.evaluate import evaluate_predictions, predict  # noqa: E402
from surgintent.engine.trainer import load_checkpoint  # noqa: E402
from surgintent.postprocess import (STATE_TO_COARSE, ReclassifyConfig, causal_prob_average,  # noqa: E402
                                    count_switches, debounce_sequence, reclassify_sequence)
from surgintent.utils.config import load_config  # noqa: E402


def per_recording(ds, fn, *arrays):
    out = np.empty(len(ds), dtype=np.int64)
    for k in range(len(ds.recs)):
        sel = ds.sample_rec == k
        out[sel] = fn(*(a[sel] for a in arrays))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/benchmark/fusion")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    rows = []
    for fold_dir in sorted((ROOT / a.runs).glob("fold*")):
        cfg = load_config(fold_dir / "config.yaml")
        model, pre, ck = load_checkpoint(fold_dir / "model.pt", a.device)
        _, _, test_recs = split_recordings(cfg)
        d = cfg["data"]
        ds = WindowDataset(test_recs, pre, d["window"], d["horizon"], 1, a.device)
        probs, reg = predict(model, ds)
        raw_f = ds.raw[ds.t].cpu().numpy()
        minutes = len(ds) / SAMPLE_RATE_HZ / 60
        variants = {
            "argmax": probs.argmax(1),
            "prob_avg_10": per_recording(ds, lambda p: causal_prob_average(p, 10).argmax(1), probs),
            "debounce_5": per_recording(ds, lambda y: debounce_sequence(y, 5), probs.argmax(1)),
        }
        for name, ang in [("reclassify_no_angle_check", 360.0), ("reclassify_75deg", 75.0)]:
            cfg_r = ReclassifyConfig(max_angle_deg=ang)
            fine = per_recording(ds, lambda y, f: reclassify_sequence(y, f, cfg_r), probs.argmax(1), raw_f)
            variants[name] = np.vectorize(lambda s: STATE_TO_COARSE[s])(fine)
        variants["prob_avg_10+debounce_5"] = per_recording(
            ds, lambda p: debounce_sequence(causal_prob_average(p, 10).argmax(1), 5), probs)
        for name, y in variants.items():
            m = evaluate_predictions(ds, pre, y, None)
            sw = sum(count_switches(y[ds.sample_rec == k]) for k in range(len(ds.recs)))
            rows.append({"fold": fold_dir.name, "variant": name, "acc": m["acc"], "macro_f1": m["macro_f1"],
                         "transition_acc": m["transition_acc"], "onset_delay_ms": m["onset_delay_median"],
                         "switches_per_min": sw / minutes})
        print(fold_dir.name, "done", flush=True)
    df = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    df.to_csv(ROOT / "results/postprocess_per_fold.csv", index=False)
    agg = df.drop(columns="fold").groupby("variant", sort=False).agg(["mean", "std"])
    agg.to_csv(ROOT / "results/postprocess.csv")
    print(agg.round(4).to_string())


if __name__ == "__main__":
    main()
