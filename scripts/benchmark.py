"""Run the experiment matrix (resumable, multi-worker on one GPU).

    python scripts/benchmark.py --suite benchmark benchmark_extra --workers 2

Suites
------
benchmark        main result: all deep models with physics-informed features, 5-fold CV
benchmark_extra  cross-session transfer + 200-frame early prediction for the feature models
raw_input        same models on the raw 6-D wrench (no feature lift), 5-fold CV
ablation         component ablation of DualBranch-Fusion on raw input, folds 0-2
horizon          early intent prediction (50/100/200 frames ahead) on raw input, folds 0-2
cross_session    train on one recording session, test on the other (raw input)
search1/search2  feature / training-option search, scored on validation recordings only

Each job writes ``runs/<suite>/<variant>/<split>/metrics.json``; finished jobs are
skipped, so the command can be interrupted and resumed at any time.
"""
from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

NOAUG = "augment.enabled=false"
FEAT = "[raw, dir, logmag, rule]"


def _m(name, hidden, **kw):
    extra = "".join(f", {k}: {v}" for k, v in kw.items())
    return f"model={{name: {name}, hidden_dim: {hidden}{extra}}}"


# raw 6-D wrench input (default.yaml: amplitude augmentation on)
RAW = {
    "rule": "model={name: rule}",
    "mlp": _m("mlp", 256),
    "tcn": _m("tcn", 64),
    "lstm": _m("lstm", 128),
    "bilstm": _m("bilstm", 128),
    "transformer": _m("transformer", 128),
    "dualbranch": _m("dualbranch", 128),
    "fusion_raw": _m("dualbranch_fusion", 128),
}
FUSION_RAW = RAW["fusion_raw"]

# physics-informed features, no augmentation (configs/dualbranch_fusion.yaml)
FEATURE_MODELS = {
    "fusion": [_m("dualbranch_fusion", 128, features=FEAT), NOAUG],
    "tcn": [_m("tcn", 64, features=FEAT), NOAUG],
    "lstm": [_m("lstm", 128, features=FEAT), NOAUG],
    "bilstm": [_m("bilstm", 128, features=FEAT), NOAUG],
    "transformer": [_m("transformer", 128, features=FEAT), NOAUG],
    "mlp": [_m("mlp", 256, features=FEAT), NOAUG],
    "fusion_raw_noaug": [FUSION_RAW, NOAUG],
}

ABLATIONS = {
    "full": [FUSION_RAW],
    "no_fusion": [_m("dualbranch_fusion", 128, use_fusion="false")],
    "no_conv_stem": [_m("dualbranch_fusion", 128, use_conv_stem="false")],
    "no_transformer": [_m("dualbranch_fusion", 128, use_transformer="false")],
    "single_task": [FUSION_RAW, "train.loss_mode=fixed", "train.w_reg=0.0"],
    "fixed_alpha": [FUSION_RAW, "train.loss_mode=fixed", "train.w_cls=2.0", "train.w_reg=1.0"],
    "no_augment": [FUSION_RAW, NOAUG],
    "window_8": [FUSION_RAW, "data.window=8"],
    "window_64": [FUSION_RAW, "data.window=64"],
    # plain dual-branch with a 3-frame window, MinMax scaling and a fixed loss weight
    "short_window_minmax": [RAW["dualbranch"], "data.window=3", "data.preprocess.scaler=minmax", NOAUG,
                            "train.loss_mode=fixed", "train.w_cls=2.0", "train.w_reg=1.0", "train.lr=5.0e-4",
                            "train.label_smoothing=0.0"],
}

SEARCH = {
    "search1": {
        "noaug_rerun": [FUSION_RAW, NOAUG],
        "feat_dir": [_m("dualbranch_fusion", 128, features="[raw, dir, logmag]"), NOAUG],
        "feat_rule": [_m("dualbranch_fusion", 128, features="[raw, rule]"), NOAUG],
        "feat_dir_rule": [_m("dualbranch_fusion", 128, features=FEAT), NOAUG],
        "feat_diff": [_m("dualbranch_fusion", 128, features="[raw, diff]"), NOAUG],
        "feat_winnorm": [_m("dualbranch_fusion", 128, features="[raw, winnorm]"), NOAUG],
        "ema": [FUSION_RAW, NOAUG, "train.ema_decay=0.999"],
        "window64": [FUSION_RAW, NOAUG, "data.window=64"],
        "long_train": [FUSION_RAW, NOAUG, "train.epochs=30", "train.patience=8"],
        "tcn_noaug": [RAW["tcn"], NOAUG],
    },
    "search2": {
        "dr_seed1": [_m("dualbranch_fusion", 128, features=FEAT), NOAUG, "seed=1"],
        "dr_diff": [_m("dualbranch_fusion", 128, features="[raw, dir, logmag, rule, diff]"), NOAUG],
        "dr_winnorm": [_m("dualbranch_fusion", 128, features="[raw, dir, logmag, rule, winnorm]"), NOAUG],
        "dr_window64": [_m("dualbranch_fusion", 128, features=FEAT), NOAUG, "data.window=64"],
        "dr_ema": [_m("dualbranch_fusion", 128, features=FEAT), NOAUG, "train.ema_decay=0.999"],
        "dr_with_aug": [_m("dualbranch_fusion", 128, features=FEAT)],
        "dr_hidden64": [_m("dualbranch_fusion", 64, features=FEAT), NOAUG],
        "tcn_dr": [_m("tcn", 64, features=FEAT), NOAUG],
    },
}

# Round-3 search on the feature model, scored on the validation recordings of ALL 5 folds
# (less selection noise than folds 0-2); the test folds are never evaluated.
FUSION_FEAT = FEATURE_MODELS["fusion"]


def _fusion(**kw):
    return [_m("dualbranch_fusion", kw.pop("hidden", 128), features=FEAT, **kw), NOAUG]


# teachers are the 5-fold benchmark checkpoints of the same fold (trained on the same split)
KD = "train.distill_teachers={}"
TEACHER_FUSION = "['runs/benchmark/fusion/fold{fold}/model.pt']"
TEACHERS2 = "['runs/benchmark/fusion/fold{fold}/model.pt', 'runs/benchmark/tcn/fold{fold}/model.pt']"

SEARCH5 = {
    "search3": {
        "base": FUSION_FEAT,
        "base_seed1": FUSION_FEAT + ["seed=1"],
        "aux_50_100": _fusion(num_aux=2) + ["data.aux_horizons=[50, 100]"],
        "aux_25_50": _fusion(num_aux=2) + ["data.aux_horizons=[25, 50]"],
        "aux_50_100_w1": _fusion(num_aux=2) + ["data.aux_horizons=[50, 100]", "train.aux_weight=1.0"],
        "rule_dropout_03": _fusion(rule_dropout=0.3),
        "rule_dropout_05": _fusion(rule_dropout=0.5),
        "label_smooth_0": FUSION_FEAT + ["train.label_smoothing=0.0"],
        "label_smooth_01": FUSION_FEAT + ["train.label_smoothing=0.1"],
        "dropout_01": _fusion(dropout=0.1),
        "dropout_03": _fusion(dropout=0.3),
        "lr_5e-4": FUSION_FEAT + ["train.lr=5.0e-4"],
        "lr_2e-3": FUSION_FEAT + ["train.lr=2.0e-3"],
        "wd_1e-3": FUSION_FEAT + ["train.weight_decay=1.0e-3"],
        "hidden_192": _fusion(hidden=192),
        "no_class_balance": FUSION_FEAT + ["train.class_balance=false"],
        "median_1": FUSION_FEAT + ["data.preprocess.median_kernel=1"],
        "median_5": FUSION_FEAT + ["data.preprocess.median_kernel=5"],
        "transformer_3l": _fusion(transformer_layers=3),
        "conv_kernel_9": _fusion(conv_kernel=9),
    },
    # round 4: (a) distil the large models into 1 kHz-capable students, (b) give the strongest
    # baseline (TCN) a comparable tuning budget so the final comparison stays fair
    "search4": {
        "mlp_base": FEATURE_MODELS["mlp"],
        "mlp_kd_fusion_tcn": FEATURE_MODELS["mlp"] + [KD.format(TEACHERS2)],
        "mlp_kd_fusion": FEATURE_MODELS["mlp"] + [KD.format(TEACHER_FUSION)],
        "mlp_kd_fusion_tcn_T4": FEATURE_MODELS["mlp"] + [KD.format(TEACHERS2), "train.distill_temperature=4.0"],
        "tcn_kd_fusion_tcn": FEATURE_MODELS["tcn"] + [KD.format(TEACHERS2)],
        "tcn_base": FEATURE_MODELS["tcn"],
        "tcn_lr_5e-4": FEATURE_MODELS["tcn"] + ["train.lr=5.0e-4"],
        "tcn_lr_2e-3": FEATURE_MODELS["tcn"] + ["train.lr=2.0e-3"],
        "tcn_dropout_01": [_m("tcn", 64, features=FEAT, dropout=0.1), NOAUG],
        "tcn_dropout_03": [_m("tcn", 64, features=FEAT, dropout=0.3), NOAUG],
        "tcn_hidden_128": [_m("tcn", 128, features=FEAT), NOAUG],
        "tcn_levels_5": [_m("tcn", 64, features=FEAT, levels=5), NOAUG],
        "tcn_label_smooth_0": FEATURE_MODELS["tcn"] + ["train.label_smoothing=0.0"],
    },
    # round 5: training-seed noise with the validation split held fixed (data.val_seed=0),
    # to tell whether the best round-3 candidate (weight decay 1e-3) is a real improvement
    "search5": {
        **{f"base_seed{s}": FUSION_FEAT + [f"seed={s}", "data.val_seed=0"] for s in (1, 2)},
        **{f"wd_1e-3_seed{s}": FUSION_FEAT + ["train.weight_decay=1.0e-3", f"seed={s}", "data.val_seed=0"]
           for s in (1, 2)},
    },
    # round 6: combine the best TCN options, replicate with fixed validation split, small MLP budget
    "search6": {
        "tcn_lr2e-3_do03": [_m("tcn", 64, features=FEAT, dropout=0.3), NOAUG, "train.lr=2.0e-3"],
        "tcn_lr2e-3_do03_ls0": [_m("tcn", 64, features=FEAT, dropout=0.3), NOAUG, "train.lr=2.0e-3",
                                "train.label_smoothing=0.0"],
        "tcn_lr3e-3": FEATURE_MODELS["tcn"] + ["train.lr=3.0e-3"],
        **{f"tcn_lr2e-3_seed{s}": FEATURE_MODELS["tcn"] + ["train.lr=2.0e-3", f"seed={s}", "data.val_seed=0"]
           for s in (1, 2)},
        **{f"tcn_base_seed{s}": FEATURE_MODELS["tcn"] + [f"seed={s}", "data.val_seed=0"] for s in (1, 2)},
        "mlp_lr2e-3": FEATURE_MODELS["mlp"] + ["train.lr=2.0e-3"],
        "mlp_dropout03": [_m("mlp", 256, features=FEAT, dropout=0.3), NOAUG],
        "fusion_wd1e-3_lr2e-3": FUSION_FEAT + ["train.weight_decay=1.0e-3", "train.lr=2.0e-3"],
    },
    # round 7: replicate the two best single-seed TCN configurations before choosing (winner's curse)
    "search7": {
        **{f"tcn_lr3e-3_seed{s}": FEATURE_MODELS["tcn"] + ["train.lr=3.0e-3", f"seed={s}", "data.val_seed=0"]
           for s in (1, 2)},
        **{f"tcn_lr2e-3_do03_seed{s}": [_m("tcn", 64, features=FEAT, dropout=0.3), NOAUG, "train.lr=2.0e-3",
                                        f"seed={s}", "data.val_seed=0"] for s in (1, 2)},
    },
}

FINAL2 = {
    "tcn_tuned": FEATURE_MODELS["tcn"] + ["train.lr=3.0e-3"],   # best 3-seed validation mean (96.97)
    "fusion": FUSION_FEAT,
    "tcn": FEATURE_MODELS["tcn"],
    "mlp": FEATURE_MODELS["mlp"],
}

# recordings whose force contradicts the label on ~100 % of active frames (scripts/audit_labels.py)
EXCLUDE = "data.exclude_train=['session1/Z-/z-8', 'session1/X+/labeled_y-4']"

SESSIONS = {"s1_to_s2": ("data/raw/session1", "data/raw/session2"),
            "s2_to_s1": ("data/raw/session2", "data/raw/session1")}


def _cross(direction, seed):
    a, b = SESSIONS[direction]
    return ["data.protocol=cross_session", f"data.train_root={a}", f"data.test_root={b}", f"seed={seed}"]


def jobs_for(suite: str):
    if suite == "benchmark":
        for (m, ov), f in itertools.product(FEATURE_MODELS.items(), range(5)):
            yield f"{suite}/{m}/fold{f}", ov + [f"data.fold={f}"]
        for f in range(5):
            yield f"{suite}/rule/fold{f}", [RAW["rule"], f"data.fold={f}"]
    elif suite == "benchmark_extra":
        feat = {"fusion": FEATURE_MODELS["fusion"], "tcn_feat": FEATURE_MODELS["tcn"]}
        for d, (m, ov), s in itertools.product(SESSIONS, feat.items(), range(2)):
            yield f"cross_session/{d}_{m}/seed{s}", ov + _cross(d, s)
        for (m, ov), f in itertools.product(feat.items(), range(3)):
            yield f"horizon/h200_{m}/fold{f}", ov + [f"data.fold={f}", "data.horizon=200"]
    elif suite == "raw_input":
        for m, f in itertools.product(RAW, range(5)):
            yield f"{suite}/{m}/fold{f}", [RAW[m], f"data.fold={f}"]
    elif suite == "horizon":
        for h, m, f in itertools.product([50, 100, 200], ["rule", "lstm", "tcn", "transformer", "fusion_raw"], range(3)):
            yield f"{suite}/h{h}_{m}/fold{f}", [RAW[m], f"data.fold={f}", f"data.horizon={h}"]
    elif suite == "ablation":
        for (v, ov), f in itertools.product(ABLATIONS.items(), range(3)):
            yield f"{suite}/{v}/fold{f}", ov + [f"data.fold={f}"]
    elif suite == "cross_session":
        variants = {m: [RAW[m]] for m in ["rule", "lstm", "transformer", "dualbranch", "fusion_raw"]}
        variants["fusion_raw_noaug"] = [FUSION_RAW, NOAUG]
        for d, (v, ov), s in itertools.product(SESSIONS, variants.items(), range(2)):
            if v == "rule" and s > 0:
                continue
            yield f"{suite}/{d}_{v}/seed{s}", ov + _cross(d, s)
    elif suite == "final2":
        # one-shot test evaluation of the configurations chosen on validation data (rounds 3-7),
        # 5 folds x 3 training seeds with the validation split held fixed
        for (m, ov), s, f in itertools.product(FINAL2.items(), range(3), range(5)):
            yield f"{suite}/{m}_seed{s}/fold{f}", ov + [f"data.fold={f}", f"seed={s}", "data.val_seed=0"]
        for d, s in itertools.product(SESSIONS, range(2)):
            yield f"cross_session/{d}_tcn_tuned/seed{s}", FINAL2["tcn_tuned"] + _cross(d, s)
    elif suite == "clean_train":
        # data-centric experiment: same as final2/tcn_tuned but without the two recordings whose forces
        # contradict their label (scripts/audit_labels.py); test folds unchanged
        for s, f in itertools.product(range(3), range(5)):
            yield (f"{suite}/tcn_tuned_seed{s}/fold{f}",
                   FINAL2["tcn_tuned"] + [f"data.fold={f}", f"seed={s}", "data.val_seed=0", EXCLUDE])
    elif suite == "rule_dropout_cross":
        # pre-declared hypothesis test (not used for selection): does hiding the rule feature during
        # training reduce the session-specific shortcut seen in cross-session transfer?
        ov = [_m("dualbranch_fusion", 128, features=FEAT, rule_dropout=0.5), NOAUG]
        for d, s in itertools.product(SESSIONS, range(2)):
            yield f"cross_session/{d}_fusion_rule_dropout05/seed{s}", ov + _cross(d, s)
    elif suite in SEARCH5:
        for (v, ov), f in itertools.product(SEARCH5[suite].items(), range(5)):
            yield f"{suite}/{v}/fold{f}", ov + [f"data.fold={f}", "eval_test=false"]
    elif suite in SEARCH:
        # selection on the validation recordings only; the test fold is never evaluated
        for (v, ov), f in itertools.product(SEARCH[suite].items(), range(3)):
            yield f"{suite}/{v}/fold{f}", ov + [f"data.fold={f}", "eval_test=false"]
    else:
        raise KeyError(suite)


def run_job(job, python):
    rel, overrides = job
    out = ROOT / "runs" / rel
    if (out / "metrics.json").exists():
        return rel, "skip", 0.0
    out.mkdir(parents=True, exist_ok=True)
    cmd = [python, str(ROOT / "scripts" / "train.py"), "--config", "configs/default.yaml", "--out", str(out),
           "--set", f"name={rel.split('/')[1]}", *overrides]
    t0 = time.time()
    with open(out / "stdout.log", "w", encoding="utf-8") as fh:
        rc = subprocess.call(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
    return rel, "ok" if rc == 0 else f"FAIL({rc})", time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", nargs="+", default=["benchmark"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()
    jobs = [j for s in a.suite for j in jobs_for(s)]
    jobs.sort(key=lambda j: "rule" not in j[0])  # rule jobs are instant: run them first
    print(f"{len(jobs)} jobs", flush=True)
    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for rel, status, sec in ex.map(lambda j: run_job(j, a.python), jobs):
            done += 1
            print(f"[{done}/{len(jobs)}] {status:8s} {sec:6.0f}s {rel}", flush=True)


if __name__ == "__main__":
    main()
