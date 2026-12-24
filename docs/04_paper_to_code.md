# 4 · Paper ↔ code map

Rows marked T are covered by a test. Values differ from the paper where [Changes since the paper](03_changes_since_the_paper.md) says so.

| Paper | Content | Code | |
|---|---|---|:-:|
| Sec. III | intra- and inter-patient split | `ecg_gap/data.py` → `split`, `ecg_gap/config.py` | T |
| Sec. III, Fig. 1 | annotations filtered before RR is computed | `ecg_gap/beats.py` → `extract_record` | T |
| Sec. III | four RR features | `ecg_gap/beats.py` → `rr_features` | T |
| Fig. 2 | window of 90 + 180 samples | `ecg_gap/beats.py` → `extract_record` | T |
| Sec. III | 45 features: 12 + 12 + 9 + 8 + 4 | `ecg_gap/features.py` | T |
| Sec. III | tree settings | `scripts/run.py` → `trees` | |
| Fig. 3 | branches of 256, 64 and 32, joined to 352 | `ecg_gap/model.py` | T |
| Table II | loss, weights, optimiser, schedule, batch size | `ecg_gap/training.py` | |
| Table II | SMOTE on class F only | `ecg_gap/training.py` → `smote_fusion` | T |
| Eqs. (1)–(5) | metrics | `ecg_gap/metrics.py` | T |
| Tables III, IV, Figs. 4, 5 | results | `results/*.json`, checked by `make check` | T |
