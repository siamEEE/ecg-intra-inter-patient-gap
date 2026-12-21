# 1 · Method

Settings below are the ones in the code. Where the published run differs from the paper's text, [Known issues](03_known_issues.md) says so.

## Data

| Database | Records | Rate | Use |
|---|---|---|---|
| MIT-BIH Arrhythmia, DS1 | 22 (+ paced records in `paper`) | 360 Hz | training |
| MIT-BIH Supraventricular (SVDB) | 78 | 128 Hz | training only, adds S beats |
| MIT-BIH Arrhythmia, DS2 | 22 (+ record 104 in `paper`) | 360 Hz | inter-patient test |

Channel 0 is used everywhere. DS1 and DS2 follow de Chazal et al. (2004).

| AAMI class | Annotation symbols |
|---|---|
| N | `N L R e j` |
| S | `A a J S` |
| V | `V E` |
| F | `F` |
| Q | `/ f Q` |

## Protocols

- **Intra-patient:** all beats are pooled, then split 80/20 at random. Beats of one patient end up on both sides.
- **Inter-patient:** training records and test records are different recordings.

## RR features

Non-beat marks are removed first. Intervals are then measured between consecutive beats.

| Feature | Definition |
|---|---|
| `pre_rr` | time since the previous beat |
| `post_rr` | time to the next beat |
| `local_avg` | mean of the last 8 intervals up to this beat |
| `prematurity` | `pre_rr / local_avg` |

Supraventricular beats look like normal beats but come early. In record 100 the mean prematurity is 0.764 for S beats and 1.003 for normal beats.

## Tree models: 45 features

| Group | Count | Content |
|---|:-:|---|
| Morphology | 12 | peak amplitude and position, slopes, QRS width, Q, S, T and P extremes, ST mean |
| Wavelet (db4, level 4) | 12 | energy, entropy, mean magnitude and deviation of d3, d4 and a4 |
| STFT | 9 | power in 0.5–5, 5–15 and 15–40 Hz, centroid, spread, entropy |
| Statistics | 8 | mean, deviation, skewness, kurtosis, range, RMS, mean slope, power |
| RR | 4 | the four features above |

Random Forest uses 300 trees. XGBoost uses 400 rounds, depth 6, learning rate 0.1, histogram method. LightGBM uses 400 rounds.

## MS-ResNet+RR

| Setting | Value |
|---|---|
| Residual block | two kernel-7 convolutions, GroupNorm (8 groups), dropout 0.2 |
| Fine / coarse / RR branch | 256 / 64 / 32 outputs, joined to 352 |
| Loss | cross-entropy with a (1 − p)⁴ factor for samples with p ≤ 0.5 |
| Class weights | updated every epoch from the per-class F1, momentum 0.85 |
| MixUp | half of the batches |
| SMOTE | class F only, training part only, waveform and RR together |
| Optimiser | Adam, 5·10⁻⁴, weight decay 3·10⁻⁴, cosine warm restarts (T₀ = 40) |
| Batch, epochs, patience | 128, up to 150, 30 (intra run of the paper: 80 and 15) |
