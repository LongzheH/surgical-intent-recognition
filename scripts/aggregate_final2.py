"""Aggregate the one-shot multi-seed test evaluation (suite ``final2``).

Every model: 5 folds x 3 training seeds (validation split fixed). Reports
mean ± std over the 15 runs, the across-fold std of the seed-averaged scores,
paired per-fold tests (seed-averaged) against the selected model, and draws
``docs/figures/final_multiseed.png``.

    python scripts/reevaluate.py && python scripts/aggregate_final2.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from surgintent.utils.misc import load_json  # noqa: E402

NAMES = {"rule": "Rule (dominant axis, 0.5 N)", "mlp": "MLP + features", "tcn": "TCN + features (default lr)",
         "tcn_tuned": "TCN + features, tuned (lr 3e-3)", "fusion": "**DualBranch-Fusion + features (ours)**"}
REF = "fusion"  # the proposed model; every other method is compared against it


def collect():
    rows = []
    for f in (ROOT / "runs/final2").glob("*_seed*/fold*/metrics_eval.json"):
        model, seed = f.parent.parent.name.rsplit("_seed", 1)
        t = load_json(f)["test"]
        rows.append({"model": model, "seed": int(seed), "fold": int(f.parent.name[4:]), "acc": t["acc"] * 100,
                     "f1": t["macro_f1"] * 100, "trans": t["transition_acc"] * 100,
                     "delay": t["onset_delay_median"], "params": load_json(f)["params"]})
    for f in (ROOT / "runs/benchmark/rule").glob("fold*/metrics_eval.json"):  # deterministic: one "seed"
        t = load_json(f)["test"]
        for s in range(3):
            rows.append({"model": "rule", "seed": s, "fold": int(f.parent.name[4:]), "acc": t["acc"] * 100,
                         "f1": t["macro_f1"] * 100, "trans": t["transition_acc"] * 100,
                         "delay": t["onset_delay_median"], "params": 0})
    return pd.DataFrame(rows)


def to_md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def main():
    df = collect()
    order = [m for m in ["rule", "mlp", "tcn", "tcn_tuned", "fusion"] if m in set(df.model)]
    per_fold = df.groupby(["model", "fold"])[["acc", "f1", "trans"]].mean()
    out = []
    for m in order:
        g = df[df.model == m]
        pf = per_fold.loc[m]
        out.append({"model": NAMES[m], "runs": len(g) if m != "rule" else 5, "params": int(g.params.iloc[0]),
                    "Acc (%)": f"{g.acc.mean():.2f} ± {g.acc.std(ddof=0):.2f}",
                    "Macro-F1 (%)": f"{g.f1.mean():.2f} ± {g.f1.std(ddof=0):.2f}",
                    "Macro-F1 seed std (pp)": f"{g.groupby('fold').f1.std(ddof=0).mean():.2f}",
                    "Transition (%)": f"{g.trans.mean():.2f}", "Onset delay": f"{g.delay.mean():.1f}"})
    main_t = pd.DataFrame(out)
    rows = []
    ref = per_fold.loc[REF].f1
    for m in order:
        if m == REF:
            continue
        d = ref - per_fold.loc[m].f1
        rows.append({"vs": NAMES[m], "ΔMacro-F1 (pp)": f"{d.mean():+.2f}", "folds better": f"{int((d > 0).sum())}/5",
                     "paired t p": f"{ttest_rel(ref, per_fold.loc[m].f1).pvalue:.3f}"})
    paired = pd.DataFrame(rows)
    md = ["## Final multi-seed test evaluation (5 folds × 3 seeds, chosen on validation data)", to_md(main_t), "",
          f"### Paired per-fold comparison (seed-averaged), {NAMES[REF]} minus method", to_md(paired), ""]
    extra = ROOT / "results/final2_extra.md"
    if extra.exists():
        md += [extra.read_text(encoding="utf-8")]
    (ROOT / "results/final2.md").write_text("\n".join(md), encoding="utf-8")
    df.to_csv(ROOT / "results/final2_runs.csv", index=False)
    print("\n".join(md))
    _figure(df, order)


def _figure(df, order):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, GRAY, INK, INK2, GRID, SURFACE = "#2a78d6", "#9a9994", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "axes.axisbelow": True, "font.size": 10})
    names = {k: v.strip("*") for k, v in NAMES.items()}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
    y = np.arange(len(order))
    for ax, col, title in [(axes[0], "f1", "Macro-F1 (%)"), (axes[1], "trans", "Transition-region accuracy (%)")]:
        for yi, m in zip(y, order):
            v = df[df.model == m][col].values
            c = BLUE if m == REF else GRAY
            ax.scatter(v, yi + np.random.default_rng(yi).uniform(-0.18, 0.18, len(v)), s=12, color=c, alpha=0.45,
                       edgecolor="none")
            ax.errorbar(v.mean(), yi, xerr=v.std(), fmt="o", color=c, ms=7, mec=SURFACE, mew=1.5, capsize=3,
                        ecolor=INK2)
            ax.text(v.mean() + v.std(), yi - 0.22, f" {v.mean():.2f}", ha="left", va="center", fontsize=8.5,
                    color=INK)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [names[m] for m in order])
    axes[0].invert_yaxis()
    fig.suptitle("Test folds, 5 folds × 3 training seeds per model (dots = runs, marker = mean ± std)",
                 x=0.01, ha="left", fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(ROOT / "docs/figures/final_multiseed.png", dpi=170)


if __name__ == "__main__":
    main()
