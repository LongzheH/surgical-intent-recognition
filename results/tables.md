## Benchmark (5-fold recording-level CV; deep models use physics-informed features)
| variant | n | params | Acc (%) | Macro-F1 (%) | Transition Acc (%) | Onset delay (frames) | Force-forecast skill |
|---|---|---|---|---|---|---|---|
| Rule (dominant axis, 0.5 N) | 5 | 0 | 92.13 ± 1.67 | 88.38 ± 1.85 | 88.03 ± 9.06 | 0.0 | – |
| MLP | 5 | 274445 | 97.13 ± 1.64 | 96.74 ± 1.77 | 88.30 ± 10.92 | 1.4 | -0.286 ± 0.143 |
| TCN | 5 | 95949 | 97.20 ± 1.54 | 96.76 ± 1.74 | 88.40 ± 9.77 | 1.4 | -0.142 ± 0.259 |
| LSTM | 5 | 225549 | 96.87 ± 1.68 | 96.43 ± 1.85 | 84.33 ± 10.95 | 3.7 | -0.566 ± 0.533 |
| Bi-LSTM | 5 | 219661 | 96.86 ± 1.78 | 96.41 ± 1.93 | 85.17 ± 10.00 | 3.6 | -0.647 ± 0.687 |
| Transformer | 5 | 417037 | 97.14 ± 1.64 | 96.72 ± 1.79 | 89.33 ± 9.91 | 1.0 | -3.629 ± 3.722 |
| DualBranch-Fusion (raw input, no aug.) | 5 | 762894 | 96.92 ± 1.41 | 96.49 ± 1.76 | 77.97 ± 11.52 | 0.5 | -0.096 ± 0.185 |
| **DualBranch-Fusion** | 5 | 764302 | 97.28 ± 1.45 | 96.81 ± 1.69 | 89.63 ± 10.65 | 1.0 | -0.238 ± 0.312 |

### Paired per-fold comparison (DualBranch-Fusion minus method)
| vs | ΔMacro-F1 (pp) | folds won | paired t p |
|---|---|---|---|
| Rule (dominant axis, 0.5 N) | +8.44 | 5/5 | 0.001 |
| MLP | +0.07 | 4/5 | 0.295 |
| TCN | +0.05 | 3/5 | 0.464 |
| LSTM | +0.38 | 5/5 | 0.037 |
| Bi-LSTM | +0.40 | 5/5 | 0.150 |
| Transformer | +0.09 | 3/5 | 0.414 |
| DualBranch-Fusion (raw input, no aug.) | +0.32 | 4/5 | 0.529 |

### Per-class recall (%)
| variant | STOP | X- | X+ | Y- | Y+ | Z- | Z+ |
|---|---|---|---|---|---|---|---|
| Rule (dominant axis, 0.5 N) | 100.0 | 94.88 | 93.66 | 38.92 | 95.71 | 97.6 | 100.0 |
| MLP | 99.67 | 94.2 | 93.68 | 99.27 | 99.78 | 92.87 | 99.64 |
| TCN | 99.72 | 94.16 | 93.35 | 98.7 | 99.79 | 93.63 | 99.77 |
| LSTM | 99.34 | 93.18 | 93.32 | 98.96 | 99.75 | 93.1 | 99.47 |
| Bi-LSTM | 99.56 | 93.68 | 93.45 | 99.33 | 99.64 | 92.35 | 99.07 |
| Transformer | 99.8 | 94.77 | 93.41 | 98.92 | 99.78 | 92.61 | 99.74 |
| DualBranch-Fusion (raw input, no aug.) | 98.17 | 94.45 | 93.34 | 98.33 | 99.73 | 94.88 | 99.7 |
| **DualBranch-Fusion** | 99.81 | 93.87 | 93.61 | 98.94 | 99.77 | 93.8 | 99.74 |

## Effect of the physics-informed features (same protocol, per architecture)
| model | Macro-F1 raw input | Macro-F1 + features | Δ | Transition raw input | Transition + features |
|---|---|---|---|---|---|
| MLP | 95.47 | 96.74 | +1.26 | 65.25 | 88.30 |
| TCN | 95.67 | 96.76 | +1.09 | 69.48 | 88.40 |
| LSTM | 94.53 | 96.43 | +1.89 | 62.65 | 84.33 |
| Bi-LSTM | 95.39 | 96.41 | +1.02 | 67.40 | 85.17 |
| Transformer | 95.00 | 96.72 | +1.72 | 68.93 | 89.33 |
| DualBranch-Fusion (raw input) | 95.91 | 96.81 | +0.90 | 70.37 | 89.63 |

## Raw 6-D wrench input (5-fold CV, amplitude augmentation)
| variant | n | params | Acc (%) | Macro-F1 (%) | Transition Acc (%) | Onset delay (frames) | Force-forecast skill |
|---|---|---|---|---|---|---|---|
| Rule (dominant axis, 0.5 N) | 5 | 0 | 92.13 ± 1.67 | 88.38 ± 1.85 | 88.03 ± 9.06 | 0.0 | – |
| MLP | 5 | 184333 | 95.64 ± 1.58 | 95.47 ± 1.84 | 65.25 ± 8.13 | -0.3 | -1.299 ± 0.962 |
| TCN | 5 | 93133 | 95.96 ± 1.94 | 95.67 ± 2.20 | 69.48 ± 10.56 | 6.3 | -1.055 ± 1.781 |
| LSTM | 5 | 219917 | 94.81 ± 2.49 | 94.53 ± 2.71 | 62.65 ± 6.57 | 18.0 | -2.457 ± 1.807 |
| Bi-LSTM | 5 | 208397 | 95.75 ± 1.97 | 95.39 ± 2.25 | 67.40 ± 9.53 | 9.9 | -1.645 ± 1.823 |
| Transformer | 5 | 415629 | 95.37 ± 2.71 | 95.00 ± 2.85 | 68.93 ± 12.12 | 4.3 | -6.961 ± 9.519 |
| DualBranch | 5 | 1009805 | 95.64 ± 1.86 | 95.30 ± 2.11 | 66.84 ± 9.07 | 5.0 | -0.008 ± 0.007 |
| DualBranch-Fusion (raw input) | 5 | 762894 | 96.22 ± 1.60 | 95.91 ± 1.80 | 70.37 ± 9.48 | 3.0 | -0.075 ± 0.033 |

## Ablation of DualBranch-Fusion (raw input, folds 0-2)
| variant | n | params | Acc (%) | Macro-F1 (%) | Transition Acc (%) | Onset delay (frames) | Force-forecast skill |
|---|---|---|---|---|---|---|---|
| fixed_alpha | 3 | 762894 | 95.44 ± 1.23 | 95.15 ± 1.16 | 69.44 ± 9.85 | 0.3 | -0.086 ± 0.060 |
| full | 3 | 762894 | 95.69 ± 0.90 | 95.46 ± 0.84 | 71.06 ± 11.82 | 5.3 | -0.062 ± 0.032 |
| no_augment | 3 | 762894 | 96.59 ± 0.15 | 96.22 ± 0.51 | 76.83 ± 14.19 | 0.7 | -0.003 ± 0.003 |
| no_conv_stem | 3 | 680590 | 94.67 ± 2.09 | 94.34 ± 1.98 | 66.35 ± 7.76 | 5.2 | -0.183 ± 0.239 |
| no_fusion | 3 | 729998 | 95.64 ± 1.11 | 95.38 ± 1.02 | 71.97 ± 11.56 | 4.3 | -0.240 ± 0.328 |
| no_transformer | 3 | 366350 | 94.86 ± 1.76 | 94.69 ± 1.58 | 68.46 ± 12.13 | 8.3 | -0.406 ± 0.249 |
| short_window_minmax | 3 | 1009805 | 94.35 ± 0.52 | 94.21 ± 0.68 | 66.99 ± 11.37 | 4.5 | -0.000 ± 0.000 |
| single_task | 3 | 762894 | 94.95 ± 2.02 | 94.70 ± 1.81 | 73.02 ± 10.29 | 3.5 | -1600.659 ± 49.168 |
| window_64 | 3 | 762894 | 95.90 ± 0.76 | 95.67 ± 0.70 | 74.86 ± 12.58 | 2.0 | -0.030 ± 0.023 |
| window_8 | 3 | 762894 | 94.74 ± 2.07 | 94.46 ± 1.94 | 67.33 ± 9.79 | 6.7 | -0.362 ± 0.450 |

## Early intent prediction – Macro-F1 (%) vs. horizon (frames ≈ ms), folds 0-2
| model | h=0 | h=50 | h=100 | h=200 |
|---|---|---|---|---|
| Rule (dominant axis, 0.5 N) | 87.22 | 86.05 | 85.28 | 83.71 |
| TCN | 95.4 | 94.46 | 93.62 | 92.1 |
| LSTM | 93.92 | 93.3 | 92.65 | 91.27 |
| Transformer | 94.19 | 94.58 | 93.78 | 92.29 |
| DualBranch-Fusion (raw input) | 95.46 | 94.53 | 93.68 | 91.2 |
| TCN + features | 96.14 | – | – | 91.39 |
| **DualBranch-Fusion** | 96.14 | – | – | 91.95 |

## Cross-session transfer (train on one session, test on the other)
| direction | model | n | Acc (%) | Macro-F1 (%) |
|---|---|---|---|---|
| s1_to_s2 | DualBranch | 2 | 84.72 ± 3.49 | 75.66 ± 6.29 |
| s1_to_s2 | **DualBranch-Fusion** | 2 | 74.09 ± 3.43 | 57.59 ± 6.94 |
| s1_to_s2 | DualBranch-Fusion (raw input) | 2 | 89.68 ± 3.26 | 84.19 ± 5.91 |
| s1_to_s2 | DualBranch-Fusion (raw input, no aug.) | 2 | 91.92 ± 1.14 | 87.89 ± 1.68 |
| s1_to_s2 | LSTM | 2 | 84.41 ± 1.84 | 75.98 ± 3.72 |
| s1_to_s2 | Rule (dominant axis, 0.5 N) | 1 | 98.50 ± 0.00 | 97.96 ± 0.00 |
| s1_to_s2 | TCN + features | 2 | 77.85 ± 2.79 | 65.08 ± 3.14 |
| s1_to_s2 | Transformer | 2 | 82.98 ± 2.20 | 72.05 ± 3.52 |
| s2_to_s1 | DualBranch | 2 | 62.39 ± 1.13 | 57.24 ± 1.31 |
| s2_to_s1 | **DualBranch-Fusion** | 2 | 84.24 ± 0.48 | 78.45 ± 1.01 |
| s2_to_s1 | DualBranch-Fusion (raw input) | 2 | 61.25 ± 3.06 | 53.56 ± 0.41 |
| s2_to_s1 | DualBranch-Fusion (raw input, no aug.) | 2 | 64.36 ± 3.27 | 57.38 ± 0.14 |
| s2_to_s1 | LSTM | 2 | 59.27 ± 3.38 | 52.77 ± 4.86 |
| s2_to_s1 | Rule (dominant axis, 0.5 N) | 1 | 86.18 ± 0.00 | 81.30 ± 0.00 |
| s2_to_s1 | TCN + features | 2 | 85.57 ± 0.26 | 80.72 ± 0.20 |
| s2_to_s1 | Transformer | 2 | 68.32 ± 3.06 | 60.75 ± 5.74 |
