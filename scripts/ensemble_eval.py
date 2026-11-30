"""Probability-averaging ensemble of trained runs (inference only).

    # development: validation recordings of folds 0-2
    python scripts/ensemble_eval.py --split val --folds 0 1 2 --members runs/search1/feat_dir_rule runs/search2/tcn_dr
    # final: test folds
    python scripts/ensemble_eval.py --split test --folds 0 1 2 3 4 --members runs/benchmark/fusion runs/benchmark/tcn

All members of one fold must share the same data split (same fold / seed);
their windows may differ – predictions are aligned on the window *end* frame.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train import split_recordings  # noqa: E402

from surgintent.data.dataset import WindowDataset  # noqa: E402
from surgintent.engine.evaluate import evaluate_predictions, predict  # noqa: E402
from surgintent.engine.trainer import load_checkpoint  # noqa: E402
from surgintent.utils.config import load_config  # noqa: E402
from surgintent.utils.misc import save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = []
    for f in a.folds:
        probs_by_t, ref = [], None
        for mem in a.members:
            d = ROOT / mem / f"fold{f}"
            cfg = load_config(d / "config.yaml")
            _, val_recs, test_recs = split_recordings(cfg)
            recs = val_recs if a.split == "val" else test_recs
            model, pre, ck = load_checkpoint(d / "model.pt", a.device)
            dc = ck["data_cfg"]
            # stride 1 so that members with different windows share the same window-end frames
            ds = WindowDataset(recs, pre, dc["window"], dc["horizon"], 1, a.device)
            p, _ = predict(model, ds)
            t = ds.t.cpu().numpy()
            probs_by_t.append(dict(zip(t.tolist(), p)))
            if ref is None or dc["window"] > ref[1]["window"]:
                ref = (ds, dc, pre)  # longest window = fewest frames, all members cover them
        ds, dc, pre = ref
        tt = ds.t.cpu().numpy().tolist()
        P = np.mean([np.stack([pb[t] for t in tt]) for pb in probs_by_t], axis=0)
        m = evaluate_predictions(ds, pre, P.argmax(1), None)
        rows.append(m)
        print(f"fold{f} {a.split}: acc={m['acc']:.4f} macro_f1={m['macro_f1']:.4f} trans={m['transition_acc']:.4f}",
              flush=True)
    f1 = np.array([r["macro_f1"] for r in rows]) * 100
    acc = np.array([r["acc"] for r in rows]) * 100
    print(f"MEAN {a.split}: macro_f1={f1.mean():.2f} ± {f1.std():.2f}  acc={acc.mean():.2f} ± {acc.std():.2f}")
    if a.out:
        save_json({"members": a.members, "split": a.split, "folds": a.folds, "per_fold": rows}, ROOT / a.out)


if __name__ == "__main__":
    main()
