# SurgIntent – Force-based Surgeon Intention Recognition

[中文 README](README.md)

A surgeon guides a robot-held orthopedic tool by hand. From the 6-axis force/torque signal (1 kHz) at the handle,
SurgIntent recognises the operator's intent – STOP, X±, Y±, Z± (drill in/out) – and drives a Diana 7 Med arm
(intent-following or force-guided B-spline trajectory following).

The project proposes **DualBranch-Fusion**, a multi-task network that takes physics-informed features as input,
models the force sequence with two temporal branches joined by a learned gate, and outputs both the operator's intent
and the next interaction wrench.

<p align="center"><img src="docs/figures/architecture.png" width="940"></p>

## Highlights

* **DualBranch-Fusion (main model)** – physics-informed features, causal-conv stem, Bi-LSTM temporal branch,
  LSTM + Transformer global branch, gated fusion, uncertainty-weighted multi-task loss (intent + next-wrench
  forecast). 5-fold CV Macro-F1 96.81 %, accuracy 97.28 %, +8.4 pp over the rule baseline (5/5 folds, p = 0.001);
  best of 8 methods on the raw input.
* **Physics-informed input representation** – smooth force direction, log-magnitude and a one-hot of the
  dominant-axis / 0.5 N rule are fed to the network, which then only learns *when the rule is wrong*
  (cross-axis coupling of real hand forces). It helps every architecture (+0.9 to +1.9 pp Macro-F1) and raises
  onset/release ("transition") accuracy from ~70 % to ~90 %.
* **Rigorous evaluation** – recording-level stratified 5-fold CV over two recording sessions, a rule baseline and
  five deep baselines under one protocol, paired per-fold tests; model selection on held-out validation recordings.
* **Full stack** – sensor protocol parser, streaming predictor bit-identical to offline inference, physics-guided
  re-classification, fail-safe controller, mock robot for hardware-free demos; 48 unit tests and CI.

## Results (5-fold recording-level CV)

The 102 recordings are split into 5 groups (stratified by session and direction); each model is trained on 4 groups and tested on the remaining one, 5 times, so every recording is tested exactly once. Splitting by whole recording keeps overlapping windows of one recording out of both train and test. Numbers are mean ± std over the 5 test folds.

| Method | Acc (%) | Macro-F1 (%) | Transition acc (%) |
|---|---|---|---|
| Rule (dominant axis, 0.5 N) | 92.13 ± 1.67 | 88.38 ± 1.85 | 88.03 |
| MLP + features | 97.13 ± 1.64 | 96.74 ± 1.77 | 88.30 |
| TCN + features | 97.20 ± 1.54 | 96.76 ± 1.74 | 88.40 |
| Transformer + features | 97.14 ± 1.64 | 96.72 ± 1.79 | 89.33 |
| **DualBranch-Fusion** | **97.28 ± 1.45** | **96.81 ± 1.69** | **89.63** |

DualBranch-Fusion beats the rule baseline on 5/5 folds (+8.4 pp, p = 0.001). With the physics-informed features,
differences between deep architectures are within 0.4 pp and not significant – the representation carries most of
the gain. A multi-seed re-evaluation (5 folds × 3 seeds, equal tuning budget for the strongest baseline) confirms this:
DualBranch-Fusion 96.71 %, tuned TCN 96.84 % (p = 0.06). DualBranch-Fusion is the main model (it also forecasts the
interaction wrench and comes with a full component ablation); the same features with a 96 k-parameter TCN are the
lightweight option for compute-limited deployment.
Full tables: [results/tables.md](results/tables.md); technical report (Chinese): [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md).

## Quick start

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or your CUDA build
pip install -r requirements.txt
python -m pytest -q
python scripts/make_synthetic_data.py                                 # synthetic data in the real format
python scripts/train.py --config configs/synthetic.yaml --set data.fold=0
python scripts/run_realtime.py --ckpt checkpoints/dualbranch_fusion_fold0.pt --decision-every 5   # no hardware needed
```

## Data

The 102 lab recordings (~1.06 M frames, two sessions) are **not public**; their description and statistics are in
[data/README.md](data/README.md), and all reported numbers are stored in `results/`. A generator for synthetic data in
the identical format lets you run tests, training, evaluation and the streaming demo end to end.
With the original data in `data/raw/`, `scripts/benchmark.py` reproduces every experiment.
The vendor robot SDK (DianaApi) is not redistributed.

## License

MIT – see [LICENSE](LICENSE).
