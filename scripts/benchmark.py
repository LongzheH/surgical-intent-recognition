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
