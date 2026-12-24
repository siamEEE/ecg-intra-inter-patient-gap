# 1 · Method

Settings below are the ones in the code.

## Data

| Database | Records | Rate | Use |
|---|---|---|---|
| MIT-BIH Arrhythmia, DS1 | 22 | 360 Hz | training |
| MIT-BIH Supraventricular (SVDB) | 78 | 128 Hz | training only, adds S beats |
| MIT-BIH Arrhythmia, DS2 | 22 | 360 Hz | inter-patient test |

Channel 0 is used everywhere. DS1 and DS2 follow de Chazal et al. (2004).

| AAMI class | Annotation symbols |
|---|---|
| N | `N L R e j` |
| S | `A a J S` |
| V | `V E` |
| F | `F` |

Paced and unclassifiable beats (`/ f Q`, class Q) count when RR intervals are measured, but they are not trained or scored. DS2 has only 7 of them, and the four paced records are left out.

## Protocols

- **Intra-patient:** all beats are pooled, then split 80/20 at random. Beats of one patient end up on both sides.
- **Inter-patient:** the models train on DS1 and SVDB and are tested on DS2.
- **Early stopping and class weights** of the network use held-out training data: 20% of the training records (inter) or 10% of the training beats (intra).

## Beats

The signal is resampled to 360 Hz if needed. Each beat is a window of 270 samples (0.75 s), 90 before the R-peak and 180 after, z-scored on its own.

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

Random Forest uses 300 trees. XGBoost uses 400 rounds, depth 6, learning rate 0.1, histogram method. LightGBM uses 400 rounds. Each beat is weighted by the square root of its balanced class weight.

## MS-ResNet+RR

| Setting | Value |
|---|---|
| Residual block | two kernel-7 convolutions, GroupNorm (8 groups), dropout 0.2 |
| Fine / coarse / RR branch | 256 / 64 / 32 outputs, joined to 352 |
| Loss | cross-entropy with a (1 − p)⁴ factor for samples with p ≤ 0.5 |
| Class weights | updated every epoch from the per-class F1, momentum 0.85 |
| MixUp | half of the batches |
| Augmentation | noise, scaling ±8%, shift ±5 samples, time scale ±8% |
| SMOTE | class F only, training part only, waveform and RR together |
| Optimiser | Adam, 5·10⁻⁴, weight decay 3·10⁻⁴, cosine warm restarts (T₀ = 40) |
| Batch, epochs, patience | 128, up to 150, 30 |
