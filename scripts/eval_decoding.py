"""Compare causal decision rules on top of trained runs (inference only).

    # select on validation recordings (all 5 folds)
    python scripts/eval_decoding.py --runs runs/search3/base --split val
    # report once on the test folds
    python scripts/eval_decoding.py --runs runs/benchmark/fusion --split test --only argmax hmm_0.999

Validation windows use stride 1 so that decoding sees a contiguous stream.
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
from surgintent.postprocess import causal_prob_average, count_switches, debounce_sequence  # noqa: E402
from surgintent.postprocess.hmm import hmm_decode  # noqa: E402
from surgintent.utils.config import load_config  # noqa: E402

VARIANTS = {
    "argmax": lambda p: p.argmax(1),
    "prob_avg_10": lambda p: causal_prob_average(p, 10).argmax(1),
    "debounce_5": lambda p: debounce_sequence(p.argmax(1), 5),
    **{f"hmm_{s}": (lambda p, s=s: hmm_decode(p, stay=s)) for s in (0.9, 0.99, 0.995, 0.999)},
    "hmm_0.99_g0.5": lambda p: hmm_decode(p, stay=0.99, gamma=0.5),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    variants = {k: v for k, v in VARIANTS.items() if not a.only or k in a.only}
    rows = []
    for f in a.folds:
        d = ROOT / a.runs / f"fold{f}"
        cfg = load_config(d / "config.yaml")
        _, val_recs, test_recs = split_recordings(cfg)
        model, pre, ck = load_checkpoint(d / "model.pt", a.device)
        dc = ck["data_cfg"]
        ds = WindowDataset(val_recs if a.split == "val" else test_recs, pre, dc["window"], dc["horizon"], 1, a.device)
        probs, _ = predict(model, ds)
        minutes = len(ds) / SAMPLE_RATE_HZ / 60
        for name, fn in variants.items():
            y = np.empty(len(ds), dtype=np.int64)
            for k in range(len(ds.recs)):
                sel = ds.sample_rec == k
                y[sel] = fn(probs[sel])
            m = evaluate_predictions(ds, pre, y, None)
            sw = sum(count_switches(y[ds.sample_rec == k]) for k in range(len(ds.recs)))
            rows.append({"fold": f, "variant": name, "macro_f1": m["macro_f1"] * 100, "acc": m["acc"] * 100,
                         "transition_acc": m["transition_acc"] * 100, "onset_delay": m["onset_delay_median"],
                         "switches_per_min": sw / minutes})
        print(f"fold{f} done", flush=True)
    df = pd.DataFrame(rows)
    agg = df.drop(columns="fold").groupby("variant", sort=False).mean().round(3)
    print(f"== {a.runs} [{a.split}]")
    print(agg.to_string())
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        agg.to_csv(ROOT / a.out)


if __name__ == "__main__":
    main()
