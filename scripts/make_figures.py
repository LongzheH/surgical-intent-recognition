"""Render all README / report figures into docs/figures/ (static PNG, light theme).

    python scripts/make_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from surgintent.constants import CLASS_NAMES  # noqa: E402
from surgintent.data.io import load_session  # noqa: E402
from surgintent.utils.misc import load_json  # noqa: E402

FIG = ROOT / "docs/figures"
FIG.mkdir(parents=True, exist_ok=True)

# validated categorical palette (fixed order) + GitHub-like neutrals
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GRAY, INK, INK2, GRID, SURFACE = "#9a9994", "#1f2328", "#59636e", "#e4e3df", "#ffffff"
plt.rcParams.update({
    "font.family": ["Segoe UI", "Microsoft YaHei", "DejaVu Sans"],
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False,
})
NAMES = {"rule": "Rule (0.5 N)", "mlp": "MLP", "tcn": "TCN", "lstm": "LSTM", "bilstm": "Bi-LSTM",
         "transformer": "Transformer", "dualbranch": "DualBranch", "fusion_raw": "DualBranch-Fusion",
         "fusion": "DualBranch-Fusion", "fusion_raw_noaug": "DualBranch-Fusion (raw, no aug.)",
         "tcn_feat": "TCN + features"}


def runs(suite, variant):
    return sorted((ROOT / "runs" / suite / variant).glob("*/metrics_eval.json"))


def fig_bars(df, suite, order, highlight, fname, subtitle, names=NAMES):
    m = df[df.suite == suite]
    order = [k for k in order if k in set(m.variant)]
    if not order:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, col, title in [(axes[0], "macro_f1", "Macro-F1 (%)"), (axes[1], "transition_acc", "Transition-region accuracy (%)")]:
        g = m.groupby("variant")[col]
        mu, sd = g.mean().reindex(order) * 100, g.std(ddof=0).reindex(order) * 100
        y = np.arange(len(order))
        ax.barh(y, mu, xerr=sd, color=[BLUE if v == highlight else GRAY for v in order], height=0.62,
                error_kw={"ecolor": INK2, "lw": 1, "capsize": 2})
        for yi, v in zip(y, mu):
            ax.text(v + sd.max() + 0.4, yi, f"{v:.1f}", va="center", color=INK, fontsize=9)
        ax.set_xlim(max(0, mu.min() - 8), 100.5)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(np.arange(len(order)), [names[v] for v in order])
    axes[0].invert_yaxis()
    fig.suptitle(subtitle, x=0.01, ha="left", color=INK2, fontsize=9, y=0.995)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=170)
    plt.close(fig)


def fig_feature_effect():
    p = ROOT / "results/feature_effect.csv"
    if not p.exists():
        return
    t = pd.read_csv(p)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    y = np.arange(len(t))
    for ax, (c1, c2, title) in zip(axes, [("Macro-F1 raw input", "Macro-F1 + features", "Macro-F1 (%)"),
                                          ("Transition raw input", "Transition + features",
                                           "Transition-region accuracy (%)")]):
        for yi, a, b in zip(y, t[c1], t[c2]):
            ax.plot([a, b], [yi, yi], color=GRID, lw=3, solid_capstyle="round", zorder=1)
        ax.scatter(t[c1], y, s=55, color=GRAY, zorder=2, label="raw 6-D wrench", edgecolor=SURFACE, lw=1.5)
        ax.scatter(t[c2], y, s=55, color=BLUE, zorder=3, label="+ direction / log|F| / rule prior",
                   edgecolor=SURFACE, lw=1.5)
        for yi, b, a in zip(y, t[c2], t[c1]):
            ax.text(max(a, b) + 0.5, yi, f"{b - a:+.1f}", va="center", fontsize=8.5, color=INK)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
        lo, hi = min(t[c1].min(), t[c2].min()), max(t[c1].max(), t[c2].max())
        ax.set_xlim(lo - 1.5, hi + 3)
    axes[0].set_yticks(y, t["model"])
    axes[0].invert_yaxis()
    h, lab = axes[1].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Effect of the physics-informed input features (same 5-fold CV protocol)", x=0.01, ha="left",
                 color=INK2, fontsize=9, y=0.995)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.2)
    fig.savefig(FIG / "feature_effect.png", dpi=170)
    plt.close(fig)


def fig_horizon():
    p = ROOT / "results/horizon.csv"
    if not p.exists():
        return
    h = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    styles = {"fusion_raw": (BLUE, "-"), "transformer": (ORANGE, "-"), "tcn": (AQUA, "-"), "lstm": (YELLOW, "-"),
              "rule": (GRAY, "--")}
    ends = []
    for mdl, (c, ls) in styles.items():
        g = h[h.model == mdl].sort_values("h")
        if g.empty:
            continue
        ax.plot(g.h, g.f1 * 100, ls, color=c, lw=2, marker="o", ms=5, mec=SURFACE, mew=1.5)
        ends.append([g.f1.iloc[-1] * 100, mdl, g.h.iloc[-1]])
    ends.sort()
    for i in range(1, len(ends)):  # de-collide end labels
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.45)
    for yv, mdl, x in ends:
        ax.annotate(NAMES[mdl], (x, yv), xytext=(8, 0), textcoords="offset points", va="center", color=INK2,
                    fontsize=8.5)
    ax.set_xlabel("prediction horizon h (frames ≈ ms ahead)")
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_title("Early intent prediction (raw input)", loc="left")
    ax.set_xticks([0, 50, 100, 200])
    ax.set_xlim(-8, 290)
    fig.tight_layout()
    fig.savefig(FIG / "early_prediction.png", dpi=170)
    plt.close(fig)


def _cm(ax, cm, title):
    cm = np.asarray(cm, float)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(7):
        for j in range(7):
            if cmn[i, j] >= 0.005:
                ax.text(j, i, f"{cmn[i, j] * 100:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if cmn[i, j] > 0.55 else INK)
    ax.set_xticks(range(7), CLASS_NAMES, fontsize=8)
    ax.set_yticks(range(7), CLASS_NAMES, fontsize=8)
    ax.set_xlabel("predicted"), ax.set_ylabel("true")
    ax.set_title(title, loc="left", fontsize=10)
    ax.grid(False)


def fig_confusions():
    rule, fus = runs("benchmark", "rule"), runs("benchmark", "fusion")
    if not (rule and fus):
        return
    total = lambda rs: sum(np.array(load_json(r)["test"]["confusion"]) for r in rs)  # noqa: E731
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 4.2))
    _cm(ax[0], total(rule), "Rule baseline (dominant axis, 0.5 N)")
    _cm(ax[1], total(fus), "DualBranch-Fusion")
    fig.suptitle("Row-normalised confusion (%), all 5 test folds", x=0.01, ha="left", color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "confusion_matrices.png", dpi=170)
    plt.close(fig)


def fig_domain_shift():
    if not (ROOT / "data/raw/session1").exists():
        return  # needs the (non-public) recordings; the committed figure is kept
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for s, c, lab in [("session1", GRAY, "session 1"), ("session2", BLUE, "session 2")]:
        recs = load_session(ROOT / f"data/raw/{s}")
        mag = np.concatenate([np.linalg.norm(r.forces[r.labels != 0, :3], axis=1) for r in recs])
        ax.hist(mag, bins=np.linspace(0, 10, 81), density=True, histtype="step", lw=2, color=c, label=lab)
    ax.axvline(0.5, color=INK2, ls=":", lw=1)
    ax.text(0.6, ax.get_ylim()[1] * 0.9, "labelling threshold 0.5 N", color=INK2, fontsize=8)
    ax.set_xlabel("|F| of active frames (N)"), ax.set_ylabel("density")
    ax.set_title("Force amplitude in the two recording sessions", loc="left")
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "domain_shift.png", dpi=170)
    plt.close(fig)


def fig_ablation(df):
    a = df[df.suite == "ablation"]
    if a.empty:
        return
    g = a.groupby("variant").macro_f1
    full = g.mean()["full"]
    order = ["no_fusion", "no_conv_stem", "no_transformer", "single_task", "fixed_alpha", "no_augment",
             "window_8", "window_64", "short_window_minmax"]
    order = [o for o in order if o in g.mean().index]
    d = (g.mean().reindex(order) - full) * 100
    labels = {"no_fusion": "w/o gated fusion", "no_conv_stem": "w/o causal-conv stem",
              "no_transformer": "w/o Transformer", "single_task": "w/o regression task",
              "fixed_alpha": "fixed loss weights (α = 2)", "no_augment": "w/o amplitude/noise aug.",
              "window_8": "window 8", "window_64": "window 64",
              "short_window_minmax": "plain DualBranch, W=3, MinMax"}
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    y = np.arange(len(order))
    ax.barh(y, d, color=[BLUE if v > 0 else GRAY for v in d], height=0.6)
    for yi, v in zip(y, d):
        ax.text(v + (0.15 if v >= 0 else -0.15), yi, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right",
                fontsize=8.5, color=INK)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(y, [labels[o] for o in order])
    ax.invert_yaxis()
    ax.set_xlabel(f"Δ Macro-F1 vs. full model (pp)   full = {full * 100:.2f}%")
    ax.set_title("Ablation of DualBranch-Fusion (raw input, folds 0-2)", loc="left")
    lim = max(abs(d).max() * 1.35, 1)
    ax.set_xlim(-lim, max(lim * 0.4, d.max() * 1.4 + 0.5))
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "ablation.png", dpi=170)
    plt.close(fig)


def main():
    df = pd.read_csv(ROOT / "results/all_runs.csv")
    fig_bars(df, "benchmark", ["rule", "mlp", "tcn", "lstm", "bilstm", "transformer", "fusion"], "fusion",
             "benchmark.png", "5-fold recording-level CV (mean ± std); deep models use physics-informed features")
    fig_bars(df, "raw_input", ["rule", "mlp", "tcn", "lstm", "bilstm", "transformer", "dualbranch", "fusion_raw"],
             "fusion_raw", "raw_input_benchmark.png", "Raw 6-D wrench input – 5-fold CV (mean ± std)")
    fig_feature_effect()
    fig_horizon()
    fig_confusions()
    fig_domain_shift()
    fig_ablation(df)
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
