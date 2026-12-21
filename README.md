<div align="center">

# ECG Arrhythmia Classification: the Intra- vs Inter-Patient Gap

**One beat-classification study, two ways of splitting the data, and how much of the score disappears on unseen patients**

[![verify](https://github.com/siamEEE/ecg-intra-inter-patient-gap/actions/workflows/verify.yml/badge.svg)](https://github.com/siamEEE/ecg-intra-inter-patient-gap/actions/workflows/verify.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-MS--ResNet%2BRR-EE4C2C)
![Data](https://img.shields.io/badge/PhysioNet-MIT--BIH%20%7C%20SVDB-0076A8)
![Conference](https://img.shields.io/badge/IEEE%20COMPAS-2026-6A4CE2)
![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)

<img src="docs/images/gap.png" width="920" alt="Published F1 scores under both protocols. Macro-F1 falls from 0.75-0.79 to 0.47-0.50 for all four models. For MS-ResNet+RR the supraventricular class falls from 0.76 to 0.27.">

*Published results. Each line joins the same model's score on patients it has seen and on patients it has not.*

</div>

---

This repository holds the code and logged results behind the COMPAS 2026 paper
**"Performance Evaluation of ECG Arrhythmia Classification: A Comparative Study of Intra-Patient and Inter-Patient Using Deep Learning and Machine Learning."**

> [!IMPORTANT]
> **The published run has an extraction bug.** While preparing this repository we found that the original annotation parser places MIT-BIH beat windows away from their labelled beats. In the saved DS2 beats, only 14.7% have the QRS where the R-peak should be, against 96.2% when the records are read correctly. The RR features are largely unaffected. The waveform input and the 41 waveform features are not.
> The numbers below are the published ones. **Please do not use them as a benchmark** until the corrected run is posted. Details and evidence: [Known issues](docs/03_known_issues.md).

The code therefore contains two pipelines:

| Pipeline | What it is | Results |
|---|---|---|
| `paper` | The original run, kept as it was, bug included | Published, below |
| `corrected` | Same models and protocols, with the official annotation reader, centred windows, the standard DS1/DS2 split and separate validation patients | Not run yet |

## Published results

| Model | Intra acc. | Intra macro-F1 | Inter acc. | Inter macro-F1 | Drop |
|---|:-:|:-:|:-:|:-:|:-:|
| Random Forest | 96.80% | 0.7549 | 90.64% | 0.4714 | 0.284 |
| XGBoost | 97.20% | 0.7918 | 86.00% | 0.4894 | 0.302 |
| LightGBM | 96.43% | 0.7945 | 87.26% | 0.4753 | 0.319 |
| MS-ResNet+RR | 95.64% | 0.7451 | 88.11% | 0.5026 | 0.243 |

**Accuracy hides the problem.** Normal beats are 87% of the test set, so a model can stay near 90% accuracy while it misses most supraventricular beats. In the published inter-patient run, 61% of them were called normal.

<img src="docs/images/confusion.png" width="820" alt="Confusion matrices of MS-ResNet+RR under both protocols, as row percentages and beat counts">

<sub><b>MS-ResNet+RR confusion matrices</b> (inter-patient: paper Fig. 5). Every published MS-ResNet+RR score can be recomputed from these counts with <code>make check</code>.</sub>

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
    CC[Concatenate, 352] --> HD[Dense head<br/>256, 128] --> O[N, S, V, F, Q]
```

## Quick start

```bash
git clone https://github.com/siamEEE/ecg-intra-inter-patient-gap
cd ecg-intra-inter-patient-gap
pip install -r requirements.txt

make check        # recompute the published numbers from the logged counts (seconds)
make test         # unit tests and every configuration on synthetic records (minutes, CPU)

make data         # download MIT-BIH and SVDB from PhysioNet
make trees        # three tree models, both protocols, corrected pipeline (CPU)
make deep         # MS-ResNet+RR, both protocols, corrected pipeline (GPU advised)
```

Add `PIPELINE=paper` to run the original pipeline. The original code used two sets of notebook settings, and some were only partly logged, so expect values close to the paper rather than identical ones.

## Guides

| # | Guide | You will find |
|---|---|---|
| 1 | [Method](docs/01_method.md) | classes, features, network, loss and training settings |
| 2 | [Reproduce](docs/02_reproduce.md) | commands, outputs, and how to run on Colab or Kaggle |
| 3 | [Known issues](docs/03_known_issues.md) | what is wrong in the published run, with evidence |
| 4 | [Paper ↔ code map](docs/04_paper_to_code.md) | the file behind each table, figure and claim |

## Repository layout

```
├── ecg_gap/                the package
│   ├── config.py           constants, record splits and the two pipelines
│   ├── annotations.py      official annotation reader and the original parser
│   ├── beats.py            beat windows and RR features
│   ├── features.py         45 hand-crafted features
│   ├── model.py            MS-ResNet+RR
│   ├── training.py         focal loss, dynamic weights, MixUp, SMOTE on class F
│   ├── data.py             caching and the intra/inter splits
│   └── metrics.py          accuracy, F1, kappa and MCC from a confusion matrix
├── scripts/                download_data, run, check_paper_numbers, check_alignment, make_figures
├── tests/                  unit tests and an end-to-end run on synthetic records
├── results/paper/          published tables and the logged confusion matrices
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
