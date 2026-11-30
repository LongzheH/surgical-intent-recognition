"""Re-evaluate every saved run with the current metric code (inference only).

Guarantees all reported numbers share one evaluation implementation, even if
the metrics were refined after some runs finished.

    python scripts/reevaluate.py --runs runs
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train import split_recordings  # noqa: E402

from surgintent.data.dataset import WindowDataset  # noqa: E402
from surgintent.data.preprocess import Preprocessor  # noqa: E402
from surgintent.engine.evaluate import evaluate_model, evaluate_predictions  # noqa: E402
from surgintent.engine.trainer import load_checkpoint  # noqa: E402
from surgintent.models import rule_predict  # noqa: E402
from surgintent.utils.config import load_config  # noqa: E402
from surgintent.utils.misc import load_json, save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    dirs = sorted(p.parent for p in (ROOT / a.runs).rglob("metrics.json"))
    for i, d in enumerate(dirs):
        if (d / "metrics_eval.json").exists() and not a.force:
            continue
        cfg = load_config(d / "config.yaml")
        if not cfg.get("eval_test", True):  # development runs: the test fold must stay untouched
            continue
        _, _, test_recs = split_recordings(cfg)
        dc = cfg["data"]
        if cfg["model"]["name"] == "rule":
            pre = Preprocessor(**dc["preprocess"]).fit(test_recs[0].forces)
            ds = WindowDataset(test_recs, pre, dc["window"], dc["horizon"], 1, a.device)
            m = evaluate_predictions(ds, pre, rule_predict(ds.raw[ds.t].cpu().numpy()), None)
        else:
            model, pre, _ = load_checkpoint(d / "model.pt", a.device)
            ds = WindowDataset(test_recs, pre, dc["window"], dc["horizon"], 1, a.device)
            m, _ = evaluate_model(model, ds, pre)
        old = load_json(d / "metrics.json")
        old["test"] = m
        save_json(old, d / "metrics_eval.json")
        print(f"[{i + 1}/{len(dirs)}] {d.relative_to(ROOT)} acc={m['acc']:.4f} delay={m['onset_delay_median']}",
              flush=True)


if __name__ == "__main__":
    main()
