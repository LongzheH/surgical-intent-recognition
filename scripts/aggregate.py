"""Aggregate all runs into CSV + Markdown tables (mean ± std over folds/seeds).

    python scripts/aggregate.py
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

NAMES = {
    "rule": "Rule (dominant axis, 0.5 N)", "mlp": "MLP", "tcn": "TCN", "lstm": "LSTM", "bilstm": "Bi-LSTM",
    "transformer": "Transformer", "dualbranch": "DualBranch", "fusion_raw": "DualBranch-Fusion (raw input)",
    "fusion_raw_noaug": "DualBranch-Fusion (raw input, no aug.)", "fusion": "**DualBranch-Fusion**",
    "tcn_feat": "TCN + features",
}
BENCH_ORDER = ["rule", "mlp", "tcn", "lstm", "bilstm", "transformer", "fusion_raw_noaug", "fusion"]
RAW_ORDER = ["rule", "mlp", "tcn", "lstm", "bilstm", "transformer", "dualbranch", "fusion_raw"]


def collect() -> pd.DataFrame:
    rows = []
    for f in (ROOT / "runs").rglob("metrics_eval.json"):
        rel = f.parent.relative_to(ROOT / "runs").parts
        if len(rel) != 3:
            continue
        suite, variant, split = rel
        m = load_json(f)
        t = m["test"]
        reg = t.get("regression", {})
        rows.append({"suite": suite, "variant": variant, "split": split, "params": m.get("params", 0),
                     "train_sec": m.get("train_sec", 0.0), "acc": t["acc"], "macro_f1": t["macro_f1"],
                     "transition_acc": t["transition_acc"], "steady_acc": t["steady_acc"],
                     "onset_delay": t["onset_delay_median"], "onset_miss": t["onset_miss_rate"],
                     "reg_mae_N": reg.get("mae_N", np.nan), "reg_skill": reg.get("skill_vs_persistence", np.nan),
                     **{f"recall_{k}": v for k, v in t["recall"].items()}})
    return pd.DataFrame(rows).sort_values(["suite", "variant", "split"]).reset_index(drop=True)


def to_md(df: pd.DataFrame, index: bool = False) -> str:
    """Markdown table without the optional ``tabulate`` dependency."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines)


def pm(s: pd.Series, pct=True, digits=2) -> str:
    k = 100 if pct else 1
    if s.isna().all():
        return "–"
    return f"{s.mean() * k:.{digits}f} ± {s.std(ddof=0) * k:.{digits}f}"


def table(df, order=None) -> pd.DataFrame:
    out = []
    for key, g in df.groupby("variant", sort=False):
        out.append({"variant": key, "n": len(g), "params": int(g.params.iloc[0]),
                    "Acc (%)": pm(g.acc), "Macro-F1 (%)": pm(g.macro_f1),
                    "Transition Acc (%)": pm(g.transition_acc),
                    "Onset delay (frames)": f"{g.onset_delay.mean():.1f}",
                    "Force-forecast skill": pm(g.reg_skill, pct=False, digits=3)})
    t = pd.DataFrame(out)
    if order:
        t = t[t.variant.isin(order)]
        t = t.assign(_o=t.variant.map({v: i for i, v in enumerate(order)})).sort_values("_o").drop(columns="_o")
    t["variant"] = t.variant.map(lambda v: NAMES.get(v, v))
    return t


def recall_table(df, order):
    rec = df.groupby("variant")[[c for c in df.columns if c.startswith("recall_")]].mean() * 100
    rec = rec.reindex([v for v in order if v in rec.index]).rename(index=NAMES)
    rec.columns = [c.replace("recall_", "") for c in rec.columns]
    return rec.round(2)


def main():
    df = collect()
    (ROOT / "results").mkdir(exist_ok=True)
    df[~df.suite.str.startswith("search")].to_csv(ROOT / "results/all_runs.csv", index=False)
    md = []
    bench, raw = df[df.suite == "benchmark"], df[df.suite == "raw_input"]

    if len(bench):
        t = table(bench, BENCH_ORDER)
        t.to_csv(ROOT / "results/benchmark.csv", index=False)
        md += ["## Benchmark (5-fold recording-level CV; deep models use physics-informed features)",
               t.pipe(to_md), ""]
        piv = bench.pivot(index="split", columns="variant", values="macro_f1")
        rows = []
        for v in [o for o in BENCH_ORDER if o in piv.columns and o != "fusion"]:
            d = (piv["fusion"] - piv[v]) * 100
            rows.append({"vs": NAMES[v], "ΔMacro-F1 (pp)": f"{d.mean():+.2f}", "folds won": f"{int((d > 0).sum())}/5",
                         "paired t p": f"{ttest_rel(piv['fusion'], piv[v]).pvalue:.3f}"})
        t = pd.DataFrame(rows)
        t.to_csv(ROOT / "results/benchmark_paired.csv", index=False)
        md += ["### Paired per-fold comparison (DualBranch-Fusion minus method)", t.pipe(to_md), ""]
        rec = recall_table(bench, BENCH_ORDER)
        rec.to_csv(ROOT / "results/benchmark_per_class_recall.csv")
        md += ["### Per-class recall (%)", to_md(rec, index=True), ""]

    if len(bench) and len(raw):
        rows = []
        for r, f in [("mlp", "mlp"), ("tcn", "tcn"), ("lstm", "lstm"), ("bilstm", "bilstm"),
                     ("transformer", "transformer"), ("fusion_raw", "fusion")]:
            a1, a2 = raw[raw.variant == r], bench[bench.variant == f]
            rows.append({"model": NAMES[r], "Macro-F1 raw input": f"{a1.macro_f1.mean() * 100:.2f}",
                         "Macro-F1 + features": f"{a2.macro_f1.mean() * 100:.2f}",
                         "Δ": f"{(a2.macro_f1.mean() - a1.macro_f1.mean()) * 100:+.2f}",
                         "Transition raw input": f"{a1.transition_acc.mean() * 100:.2f}",
                         "Transition + features": f"{a2.transition_acc.mean() * 100:.2f}"})
        t = pd.DataFrame(rows)
        t.to_csv(ROOT / "results/feature_effect.csv", index=False)
        md += ["## Effect of the physics-informed features (same protocol, per architecture)", t.pipe(to_md), ""]

    if len(raw):
        t = table(raw, RAW_ORDER)
        t.to_csv(ROOT / "results/raw_input.csv", index=False)
        md += ["## Raw 6-D wrench input (5-fold CV, amplitude augmentation)", t.pipe(to_md), ""]

    ab = df[df.suite == "ablation"]
    if len(ab):
        t = table(ab)
        t.to_csv(ROOT / "results/ablation.csv", index=False)
        md += ["## Ablation of DualBranch-Fusion (raw input, folds 0-2)", t.pipe(to_md), ""]

    hz = df[df.suite == "horizon"].copy()
    if len(hz):
        hz["h"] = hz.variant.str.extract(r"h(\d+)_")[0].astype(int)
        hz["model"] = hz.variant.str.replace(r"h\d+_", "", regex=True)
        folds = hz.split.unique()
        b_raw = raw[raw.variant.isin(["rule", "lstm", "tcn", "transformer", "fusion_raw"]) & raw.split.isin(folds)]
        b_feat = bench[bench.variant.isin(["fusion", "tcn"]) & bench.split.isin(folds)].copy()
        b_feat["variant"] = b_feat.variant.map({"fusion": "fusion", "tcn": "tcn_feat"})
        base = pd.concat([b_raw, b_feat]).assign(h=0)
        base["model"] = base.variant
        hz = pd.concat([base, hz])
        piv = hz.groupby(["model", "h"]).agg(acc=("acc", "mean"), acc_std=("acc", "std"),
                                             f1=("macro_f1", "mean"), trans=("transition_acc", "mean"),
                                             reg_skill=("reg_skill", "mean"))
        piv.to_csv(ROOT / "results/horizon.csv")
        wide = (hz.groupby(["model", "h"]).macro_f1.mean() * 100).unstack("h").round(2)
        order = ["rule", "tcn", "lstm", "transformer", "fusion_raw", "tcn_feat", "fusion"]
        wide = wide.reindex([m for m in order if m in wide.index]).rename(index=NAMES)
        wide.columns = [f"h={c}" for c in wide.columns]
        md += ["## Early intent prediction – Macro-F1 (%) vs. horizon (frames ≈ ms), folds 0-2",
               to_md(wide.fillna("–"), index=True), ""]

    cs = df[df.suite == "cross_session"].copy()
    if len(cs):
        cs["direction"] = cs.variant.str.extract(r"^(s\d_to_s\d)")[0]
        cs["model"] = cs.variant.str.replace(r"^s\d_to_s\d_", "", regex=True)
        out = [{"direction": d, "model": NAMES.get(m, m), "n": len(g), "Acc (%)": pm(g.acc),
                "Macro-F1 (%)": pm(g.macro_f1)} for (d, m), g in cs.groupby(["direction", "model"], sort=True)]
        t = pd.DataFrame(out)
        t.to_csv(ROOT / "results/cross_session.csv", index=False)
        md += ["## Cross-session transfer (train on one session, test on the other)", t.pipe(to_md), ""]

    (ROOT / "results/tables.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
