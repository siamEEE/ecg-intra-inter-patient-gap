# 3 · Known issues in the published run

Found in December 2026, while the original notebooks were being turned into this repository. The `paper` pipeline keeps all of these on purpose. The `corrected` pipeline fixes items 1 to 6.

| # | Issue | Affects | Evidence |
|---|---|---|---|
| 1 | Annotation parser shifts MIT-BIH beat positions | waveforms, 41 features | saved DS2 beats, record 100 |
| 2 | SVDB windows cut with a different time span | waveforms, 41 features | reproduced |
| 3 | Paced record 104 is in the test set | class Q, macro-F1 | beat counts |
| 4 | The test set was used for early stopping and class weights | MS-ResNet+RR | training code and log |
| 5 | The two protocols did not share every setting | size of the gap | code and logs |
| 6 | Normalisation differs from the text | description | code |
| 7 | Records 201 and 202 are the same person | DS1/DS2 disjointness | database documentation |

## 1. Beat windows are displaced

The original notebook read `.atr` files with a hand-written parser. It does not handle text notes (annotation code 63), such as the rhythm label `(N`. The note's characters are read as if they were time steps, so every later beat is placed too late.

![Record 100: one beat at its true position and at the position used, and 60 windows from each reader](images/alignment.png)

- In record 100 all 2,273 beats move by 555 or 556 samples (1.54 s). The labels stay in the right order.
- Every further note in a record adds to the shift. Beats pushed past the end of the signal are lost.
- The loss is visible in the published counts. Record 104 has 1,398 beats of class Q (`/` and `Q`), but only 1,364 are in the test set. In total, DS2 gave 47,686 beats. An earlier extraction with the official reader had given 49,692.
- **RR features survive**, because differences between shifted positions are unchanged. The exception is the one interval that spans a note.

**Check on the saved beats.** `scripts/check_alignment.py` counts the beats whose steepest slope (the QRS) lies within 50 ms of sample 90, where the R-peak should be. A QRS at a random position would give about 14%.

| Saved DS2 array | Beats | QRS at the R-peak position |
|---|:-:|:-:|
| Earlier extraction, official reader | 49,692 | 96.2% |
| Extraction used for the paper | 47,686 | **14.7%** |

The second array is DS2 before record 104 was added (item 3). With the 1,529 beats of that record it becomes the published test set of 49,215 beats.

**What it means.** The waveform branch of MS-ResNet+RR and 41 of the 45 tree features were computed on windows that are not centred on the labelled MIT-BIH beat. This changes the scores under both protocols by an unknown amount. Conclusions about beat shape cannot be drawn from the published run.

## 2. SVDB windows cover a different time span

SVDB is sampled at 128 Hz. The original code cut 270 samples at 128 Hz, resampled them to 759, and kept the first 270. The result spans −0.70 s to +0.05 s around the R-peak, with the peak at sample 253. MIT-BIH windows were meant to span −0.25 s to +0.50 s, with the peak at sample 90.

The corrected pipeline resamples the whole signal to 360 Hz first.

## 3. Record 104 is in the test set

The paper says the split follows de Chazal et al. That split has 7 class-Q beats in DS2, while Table I lists 1,371. Between the logged extraction and the final arrays, 163 N, 2 V and 1,364 Q beats moved from training to test. Only record 104, a paced recording, has 163 normal and 2 ventricular beats. The other paced records (102, 107, 217) are in the training set.

The record was moved, not copied, so it does not leak. But the published macro-F1 is not comparable with DS2 results elsewhere. Averaged over N, S, V and F only, the published inter-patient macro-F1 of MS-ResNet+RR is 0.479 instead of 0.503.

## 4. The test set guided training

In both deep runs, the data that chose the best epoch and set the class weights after each epoch was the test set itself. This makes the published MS-ResNet+RR scores optimistic under both protocols. The corrected pipeline uses held-out training data instead: 20% of the training patients (inter) or 10% of the training beats (intra).

## 5. Settings that differed between the protocols

The paper describes one identical pipeline. The code and logs show these differences:

| Setting | Intra run | Inter run |
|---|---|---|
| Epoch limit, patience | 80, 15 | 150, 30 |
| Augmentation | scaling ±5%, shift ±3 | noise, scaling ±8%, shift ±5, time scale ±8% |
| RR input of the network | seconds | scaled to about 0–1 |
| Cap on class weights | 15 | 20 |
| Tree class weights | balanced (none for XGBoost) | square root of balanced |

The corrected pipeline uses one recipe for both.

## 6. Normalisation

The paper states z-score normalisation per beat. The code scaled each record to 0–1. The corrected pipeline uses the z-score.

Beats marked `f` (fusion of paced and normal) were also missing from the parser's table and were dropped.

## 7. Records 201 and 202

These two records come from the same person. The standard split puts 201 in DS1 and 202 in DS2, so "no shared patients" is off by one in every study that uses it, including the corrected pipeline.
