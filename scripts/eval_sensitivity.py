"""Sensitivity analysis: test metrics with / without the recordings flagged by audit_labels.py.

The MAIN results always use the full test folds. This script additionally
reports the same predictions restricted to the recordings whose labels are
consistent with the measured forces, to show how much of the remaining error
is explained by the two suspected mis-labelled recordings.

    python scripts/eval_sensitivity.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train import split_recordings  # noqa: E402

from surgintent.data.dataset import WindowDataset  # noqa: E402
from surgintent.data.preprocess import Preprocessor  # noqa: E402
from surgintent.engine.evaluate import evaluate_predictions, predict  # noqa: E402
from surgintent.engine.trainer import load_checkpoint  # noqa: E402
from surgintent.models import rule_predict  # noqa: E402
from surgintent.utils.config import load_config  # noqa: E402

FLAGGED = {"session1/Z-/z-8", "session1/X+/labeled_y-4"}
MODELS = {
    "Rule (dominant axis, 0.5 N)": ("runs/benchmark/rule", [None]),
    "DualBranch-Fusion + features": ("runs/final2/fusion_seed{s}", [0, 1, 2]),
    "TCN + features, tuned": ("runs/final2/tcn_tuned_seed{s}", [0, 1, 2]),
    "TCN + features, tuned, cleaned training data": ("runs/clean_train/tcn_tuned_seed{s}", [0, 1, 2]),
}


def subset(ds, keep_recs):
    """WindowDataset restricted to a subset of its recordings (same preprocessing)."""
    return [r for r in ds.recs if f"{r.session}/{r.folder}/{r.name}" in keep_recs]


def main():
    rows = []
    for name, (pattern, seeds) in MODELS.items():
        for s in seeds:
            for f in range(5):
                d = ROOT / pattern.format(s=s) / f"fold{f}"
                cfg = load_config(d / "config.yaml")
                _, _, test_recs = split_recordings(cfg)
                clean = [r for r in test_recs if f"{r.session}/{r.folder}/{r.name}" not in FLAGGED]
                for tag, recs in [("full", test_recs), ("clean", clean)]:
                    if s is None:
                        pre = Preprocessor(**cfg["data"]["preprocess"]).fit(recs[0].forces)
                        ds = WindowDataset(recs, pre, cfg["data"]["window"], 0, 1, "cuda")
                        y = rule_predict(ds.raw[ds.t].cpu().numpy())
                    else:
                        model, pre, ck = load_checkpoint(d / "model.pt", "cuda")
                        ds = WindowDataset(recs, pre, ck["data_cfg"]["window"], 0, 1, "cuda")
                        y = predict(model, ds)[0].argmax(1)
                    m = evaluate_predictions(ds, pre, y, None)
                    rows.append({"model": name, "seed": s, "fold": f, "test_set": tag,
                                 "acc": m["acc"] * 100, "macro_f1": m["macro_f1"] * 100})
        print(name, "done", flush=True)
    df = pd.DataFrame(rows)
    t = df.groupby(["model", "test_set"], sort=False)[["acc", "macro_f1"]].agg(["mean", "std"]).round(2)
    print(t.to_string())
    t.to_csv(ROOT / "results/sensitivity_flagged.csv")
    df.to_csv(ROOT / "results/sensitivity_flagged_runs.csv", index=False)


if __name__ == "__main__":
    main()
