"""Summarise search runs using VALIDATION metrics only.

    python scripts/search_summary.py search1 [search2 ...]
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from surgintent.utils.misc import load_json  # noqa: E402


def main():
    suites = sys.argv[1:] or ["search1"]
    rows = []
    for s in suites:
        for f in (ROOT / "runs" / s).glob("*/fold*/metrics.json"):
            m = load_json(f)
            assert "test" not in m, f"{f} contains test metrics – not a development run"
            v = m["val"]
            rows.append({"suite": s, "variant": f.parent.parent.name, "fold": f.parent.name, "val_f1": v["macro_f1"] * 100,
                         "val_acc": v["acc"] * 100, "val_trans": v["transition_acc"] * 100,
                         "params": m["params"], "sec": m["train_sec"]})
    df = pd.DataFrame(rows)
    piv = df.pivot_table(index=["suite", "variant"], columns="fold", values="val_f1")
    agg = df.groupby(["suite", "variant"]).agg(val_f1=("val_f1", "mean"), val_acc=("val_acc", "mean"),
                                               val_trans=("val_trans", "mean"), n=("fold", "size"),
                                               params=("params", "first"), sec=("sec", "mean"))
    out = agg.join(piv).sort_values("val_f1", ascending=False).round(2)
    pd.set_option("display.width", 200)
    print(out.to_string())
    out.to_csv(ROOT / "results" / f"search_{'_'.join(suites)}.csv")


if __name__ == "__main__":
    main()
