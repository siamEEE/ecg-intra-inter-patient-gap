<div align="center">

# ECG Arrhythmia Classification: the Intra- vs Inter-Patient Gap

**One beat-classification study, two ways of splitting the data, and how much of the score disappears on unseen patients**

[![verify](https://github.com/siamEEE/ecg-intra-inter-patient-gap/actions/workflows/verify.yml/badge.svg)](https://github.com/siamEEE/ecg-intra-inter-patient-gap/actions/workflows/verify.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-MS--ResNet%2BRR-EE4C2C)
![Data](https://img.shields.io/badge/PhysioNet-MIT--BIH%20%7C%20SVDB-0076A8)
![Conference](https://img.shields.io/badge/IEEE%20COMPAS-2026-6A4CE2)
![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)

<img src="docs/images/gap.png" width="920" alt="Intra- and inter-patient scores of four models. Macro-F1 falls from 0.89-0.91 to 0.52-0.59, and F1 of supraventricular beats from 0.87-0.89 to 0.17-0.44.">

*Each line joins the same model's score on patients it has seen and on patients it has not.*

</div>

---

Code and results for the study in the IEEE COMPAS 2026 paper
**"Performance Evaluation of ECG Arrhythmia Classification: A Comparative Study of Intra-Patient and Inter-Patient Using Deep Learning and Machine Learning."**
Four classifiers are trained on MIT-BIH and SVDB heartbeats, once with patients mixed between training and test, and once with separate patients.

*This code uses corrected beat extraction and evaluation, so its numbers differ from the paper: [changes since the paper](docs/03_changes_since_the_paper.md).*

## Results

| Model | Intra acc. | Intra macro-F1 | Inter acc. | Inter macro-F1 | Drop |
|---|:-:|:-:|:-:|:-:|:-:|
| Random Forest | 98.28% | 0.8881 | 93.77% | 0.5172 | 0.371 |
| XGBoost | 98.38% | 0.9065 | 92.41% | 0.5861 | 0.320 |
| LightGBM | 98.44% | 0.9110 | 92.97% | 0.5726 | 0.338 |
| MS-ResNet+RR | 98.38% | 0.9145 | 81.14% | 0.5402 | 0.374 |

F1 per class, intra → inter:

| Model | N normal | S supraventricular | V ventricular | F fusion |
|---|:-:|:-:|:-:|:-:|
| Random Forest | 0.99 → 0.97 | 0.88 → 0.17 | 0.94 → 0.93 | 0.74 → 0.00 |
| XGBoost | 0.99 → 0.96 | 0.88 → 0.44 | 0.95 → 0.94 | 0.80 → 0.00 |
| LightGBM | 0.99 → 0.96 | 0.89 → 0.40 | 0.96 → 0.93 | 0.81 → 0.00 |
| MS-ResNet+RR | 0.99 → 0.89 | 0.87 → 0.43 | 0.96 → 0.83 | 0.83 → 0.00 |

- **Every model drops by 0.32 to 0.37 macro-F1** on unseen patients, although three of them keep more than 92% accuracy.
- **The loss sits in the rare classes.** Supraventricular F1 falls to 0.44 or lower, and fusion beats are almost never found. Tree models keep their ventricular F1.
- **XGBoost generalises best.** MS-ResNet+RR has a narrow lead on known patients, but on new ones it labels 14% of normal beats as fusion.

<img src="docs/images/confusion.png" width="760" alt="Inter-patient confusion matrices of XGBoost and MS-ResNet+RR, as row percentages and beat counts">

**Limits.** Each model was trained once, with one random seed. The intra-patient test set is drawn from all beats, about two thirds of them from SVDB, while the inter-patient test set is DS2 only, so part of the gap can come from the different mix of recordings. Records 201 (DS1) and 202 (DS2) belong to the same person in the standard split.

## How it works

```mermaid
flowchart LR
    A[MIT-BIH + SVDB<br/>PhysioNet records] --> B[Keep beat annotations only<br/>map to AAMI classes]
    B --> C[RR features<br/>previous, next, local mean, prematurity]
    B --> D[270-sample window<br/>90 before R, 180 after]
    C --> E
    D --> E{Split}
    E -->|intra: random 80/20 over beats| F[Train and test]
    E -->|inter: DS1 + SVDB / DS2| F
    F --> G[45 features<br/>Random Forest, XGBoost, LightGBM]
    F --> H[Raw beat + RR<br/>MS-ResNet+RR]
```

```mermaid
flowchart LR
    X[Beat, 270 samples] --> FI[Fine branch, 360 Hz<br/>5 residual blocks] -->|256| CC
    X --> CO[Coarse branch, pooled to 90 Hz<br/>3 residual blocks] -->|64| CC
    R[4 RR features] --> ML[RR branch<br/>2-layer MLP] -->|32| CC
    CC[Concatenate, 352] --> HD[Dense head<br/>256, 128] --> O[N, S, V, F]
```

## Quick start

```bash
git clone https://github.com/siamEEE/ecg-intra-inter-patient-gap
cd ecg-intra-inter-patient-gap
pip install -r requirements.txt

make check        # recompute every reported metric from the confusion matrices (seconds)
make test         # unit tests and every configuration on synthetic records (minutes, CPU)

make data         # download MIT-BIH and SVDB from PhysioNet
make trees        # three tree models, both protocols (CPU)
make deep         # MS-ResNet+RR, both protocols (GPU advised)
```

## Guides

| # | Guide | You will find |
|---|---|---|
| 1 | [Method](docs/01_method.md) | classes, features, network, loss and training settings |
| 2 | [Reproduce](docs/02_reproduce.md) | commands, outputs, and how to run on Colab or Kaggle |
| 3 | [Changes since the paper](docs/03_changes_since_the_paper.md) | what differs from the paper, and which findings hold |
| 4 | [Paper ↔ code map](docs/04_paper_to_code.md) | the file behind each part of the paper |

## Repository layout

```
├── ecg_gap/                the package
│   ├── config.py           constants, class map and record split
│   ├── beats.py            beat windows and RR features
│   ├── features.py         45 hand-crafted features
│   ├── model.py            MS-ResNet+RR
│   ├── training.py         focal loss, dynamic weights, MixUp, SMOTE on class F
│   ├── data.py             caching and the intra/inter splits
│   └── metrics.py          accuracy, F1, kappa and MCC from a confusion matrix
├── scripts/                download_data, run, check_results, make_figures
├── tests/                  unit tests and an end-to-end run on synthetic records
├── results/                metrics and confusion matrix of every run, and the run log
└── docs/                   guides and figures
```

## Citation

```bibtex
@inproceedings{mahtab2026ecg,
  title     = {Performance Evaluation of ECG Arrhythmia Classification: A Comparative Study of
               Intra-Patient and Inter-Patient Using Deep Learning and Machine Learning},
  author    = {Mahtab, Juhaer and Saha, Arajit},
  booktitle = {2026 IEEE 3rd International Conference on Computing, Applications and Systems (COMPAS)},
  address   = {Dhaka, Bangladesh},
  year      = {2026}
}
```

The paper is on IEEE Xplore, in the [COMPAS 2026 proceedings](https://ieeexplore.ieee.org/xpl/conhome/11833963/proceeding). It is not included in this repository. Please also cite the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) and the [MIT-BIH Supraventricular Arrhythmia Database](https://physionet.org/content/svdb/1.0.0/) if you use the data.

## License

Code is released under the [MIT License](LICENSE). The ECG records are not redistributed here and keep their own PhysioNet licence. This is research code and not a medical device.
