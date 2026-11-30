### Pre-declared secondary evaluations (inference only unless stated)

| Evaluation | Result |
|---|---|
| Seed ensemble, tuned TCN (3 seeds) | Macro-F1 96.87 ± 1.68 (single model 96.84) |
| Seed ensemble, DualBranch-Fusion (3 seeds) | 96.72 ± 1.80 (single 96.71) |
| Ensemble of both (6 models) | 96.84 ± 1.70 |
| Decoding, tuned TCN seed 0 – argmax | F1 96.80, transition 90.0 %, onset 1.0 fr, 61.4 switches/min |
| Decoding – HMM (stay 0.99, chosen on validation) | F1 96.71, transition 87.5 %, onset 2.5 fr, 51.5 switches/min |
| Decoding – probability average (10 frames) | F1 96.58, transition 83.8 %, onset 5.6 fr, 34.4 switches/min |
| Decoding – debounce (5 frames) | F1 96.60, transition 84.4 %, onset 5.0 fr, 36.0 switches/min |
| Cross-session S1→S2 / S2→S1, tuned TCN (2 seeds) | 76.44 % / 82.71 % (rule 98.50 / 86.18) |
| Cross-session, Fusion + rule dropout 0.5 (pre-declared hypothesis) | 85.28 % / 76.49 % (without: 74.09 / 84.24) |

### Error analysis and data-quality audit (tuned TCN, seed 0, all test folds)

* 77 % of the remaining errors lie ≥ 200 frames away from any label change (steady state), only 12 % within 10 frames of a change.
* 6 of 102 recordings contain 84 % of all errors. `scripts/audit_labels.py` (model-free) flags 2 recordings whose force along the
  labelled direction is opposite on ~100 % of active frames (`session1/Z-/z-8`, `session1/X+/labeled_y-4`): suspected mis-filed / sign-flipped.
  They were found while analysing test errors; the audit criterion itself does not use any model.

| Model (5 folds × 3 seeds) | Macro-F1 full test | Macro-F1 without the 2 flagged recordings |
|---|---|---|
| Rule | 88.38 | 89.08 |
| DualBranch-Fusion + features | 96.71 | 97.45 |
| TCN + features, tuned | 96.84 | 97.58 |
| TCN + features, tuned, flagged recordings removed from training | 96.88 | 97.63 |

Main results are always reported on the full test folds.
