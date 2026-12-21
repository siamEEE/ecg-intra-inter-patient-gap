# 4 · Paper ↔ code map

Rows marked ✓ are checked by `make check`. Rows marked T are covered by a test.

| Paper | Claim | Code or data | |
|---|---|---|:-:|
| Table I | beats per class, 172,565 and 49,215 in total | `results/paper/beat_counts.csv` | ✓ |
| Sec. III | intra-patient split, random 80/20 | `ecg_gap/data.py` → `split` | T |
| Sec. III | inter-patient split | `ecg_gap/config.py`; see [issue 3](03_known_issues.md#3-record-104-is-in-the-test-set) | T |
| Sec. III, Fig. 1 | annotations filtered before RR is computed | `ecg_gap/beats.py` → `extract_record` | T |
| Sec. III | four RR features | `ecg_gap/beats.py` → `rr_features` | T |
| Fig. 2 | window of 90 + 180 samples | `corrected` pipeline; the published run differs, see [issue 1](03_known_issues.md#1-beat-windows-are-displaced) | T |
| Sec. III | 45 features: 12 + 12 + 9 + 8 + 4 | `ecg_gap/features.py` | T |
| Sec. III | tree settings (300 trees; 400 rounds, depth 6, 0.1; 400 rounds) | `scripts/run.py` → `trees` | |
| Fig. 3 | branches of 256, 64 and 32, joined to 352 | `ecg_gap/model.py` | T |
| Table II | loss, weights, optimiser, schedule, batch size | `ecg_gap/training.py` | |
| Table II | SMOTE on class F only | `ecg_gap/training.py` → `smote_fusion` | T |
| Table III | accuracy, MS-ResNet+RR | recomputed from the confusion matrices | ✓ |
| Table III | accuracy, tree models | `results/paper/models.csv`, from the run logs | |
| Table IV | per-class F1 of MS-ResNet+RR | recomputed from the confusion matrices | ✓ |
| Fig. 4 | macro-F1, all models | recomputed (trees: from logged class F1s) | ✓ |
| Fig. 5 | inter-patient confusion matrix | `results/paper/confusion_inter.csv` | ✓ |
| Eqs. (1)–(5) | metrics | `ecg_gap/metrics.py` | T |

## Values from the logs rather than the paper

- `confusion_intra.csv`, kappa and MCC of both deep runs.
- Per-class F1 of the tree models, logged with 3 decimals (intra) and 2 decimals (inter).

## Where the code comes from

The original notebooks were cleaned up and split into modules. The parser, window rules, network, loss and both training recipes follow the notebook code. The F-class SMOTE target is 4,000. One version of the inter-patient notebook used 3,000, and the log does not say which one produced the final run.
