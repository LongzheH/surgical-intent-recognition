"""Single-sample (batch=1) CPU inference latency of every architecture.

The sensor streams at 1 kHz, so the per-sample budget is 1 ms. Results are
written to ``results/latency.csv``.

    python scripts/benchmark_latency.py --threads 1
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from surgintent.models import build_model, count_parameters  # noqa: E402

MODELS = {
    "mlp": {"name": "mlp", "hidden_dim": 256},
    "tcn": {"name": "tcn", "hidden_dim": 64},
    "lstm": {"name": "lstm", "hidden_dim": 128},
    "bilstm": {"name": "bilstm", "hidden_dim": 128},
    "transformer": {"name": "transformer", "hidden_dim": 128},
    "dualbranch (W=3)": ({"name": "dualbranch", "hidden_dim": 128}, 3),
    "dualbranch": {"name": "dualbranch", "hidden_dim": 128},
    "dualbranch_fusion": {"name": "dualbranch_fusion", "hidden_dim": 128, "features": ["raw", "dir", "logmag", "rule"]},
}


def bench(model, window, n=2000, warmup=200):
    x = torch.randn(1, window, 6)
    model.eval()
    ts = torch.jit.trace(model, x, check_trace=False)
    with torch.no_grad():
        for _ in range(warmup):
            ts(x)
        lat = []
        for _ in range(n):
            t0 = time.perf_counter()
            ts(x)
            lat.append((time.perf_counter() - t0) * 1e3)
    return np.percentile(lat, [50, 99])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--window", type=int, default=32)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    rows = []
    for name, spec in MODELS.items():
        cfg, w = spec if isinstance(spec, tuple) else (spec, a.window)
        m = build_model(cfg, w)
        p50, p99 = bench(m, w)
        rows.append({"model": name, "window": w, "params": count_parameters(m), "cpu_p50_ms": p50, "cpu_p99_ms": p99})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results/latency.csv", index=False)


if __name__ == "__main__":
    main()
