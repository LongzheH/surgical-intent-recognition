"""Generate a small synthetic hand-guiding dataset in the exact format of the real one.

The real recordings are not published. This script lets anyone run the whole
pipeline (tests, training, evaluation, streaming demo) end to end::

    python scripts/make_synthetic_data.py            # -> data/synthetic/session{1,2}/<dir>/*.csv
    python scripts/train.py --config configs/synthetic.yaml --set data.fold=0

Each recording: rest -> 2-3 smooth pushes along the commanded TCP direction
(raised-cosine envelopes) with cross-axis coupling, sensor drift and noise.
Session 1 uses light forces (~1 N), session 2 firmer ones (~3 N), mimicking the
amplitude shift of the real data. Labels follow the real labelling rule:
folder direction if max(|Fx|,|Fy|,|Fz|) >= 0.5 N, else STOP.

Numbers obtained on this data say nothing about the real task.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from surgintent.constants import (CLASS_UNIT_VECTORS, CSV_FEATURE_COLUMNS, CSV_LABEL_COLUMN,  # noqa: E402
                                  FOLDER_TO_LABEL, LABEL_FORCE_THRESHOLD)


def recording(rng, label: int, amp: float, T: int) -> pd.DataFrame:
    direction = np.array(CLASS_UNIT_VECTORS[label])
    f = np.zeros((T, 3))
    t = 0.15 * T * rng.uniform(0.7, 1.3)
    while t < 0.85 * T:
        dur = rng.uniform(0.15, 0.3) * T
        a = amp * rng.uniform(0.6, 1.4)
        coupling = rng.normal(0, 0.35, 3) * (1 - np.abs(direction))  # off-axis hand force
        idx = np.arange(int(t), min(int(t + dur), T))
        env = 0.5 * (1 - np.cos(2 * np.pi * (idx - t) / dur))
        f[idx] += np.outer(env, a * (direction + coupling))
        t += dur + rng.uniform(0.05, 0.15) * T
    f += np.cumsum(rng.normal(0, 0.002, (T, 3)), 0)  # slow drift
    f += rng.normal(0, 0.02, (T, 3))                  # sensor noise
    torque = f @ rng.normal(0, 0.05, (3, 3)) + rng.normal(0, 0.002, (T, 3))
    y = np.where(np.abs(f).max(1) >= LABEL_FORCE_THRESHOLD, label, 0)
    df = pd.DataFrame(np.hstack([f, torque]).astype(np.float32), columns=CSV_FEATURE_COLUMNS)
    df[CSV_LABEL_COLUMN] = y
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--per-class", type=int, default=3)
    ap.add_argument("--frames", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    n = 0
    for session, amp in [("session1", 1.0), ("session2", 3.0)]:
        for folder, label in FOLDER_TO_LABEL.items():
            d = ROOT / a.out / session / folder
            d.mkdir(parents=True, exist_ok=True)
            for i in range(a.per_class):
                recording(rng, label, amp, a.frames).to_csv(d / f"synthetic_{i}.csv", index=False)
                n += 1
    print(f"wrote {n} synthetic recordings to {ROOT / a.out}")


if __name__ == "__main__":
    main()
