# 3 · Changes since the paper

The code here is a revised version of the one used for the COMPAS 2026 paper. The models, features and protocols are the same. Beat extraction and evaluation were corrected, so the numbers differ.

| | Paper version | This repository |
|---|---|---|
| MIT-BIH beat windows | displaced by an annotation-parsing error (555 samples in record 100) | centred on the annotated beat, read with the WFDB library |
| SVDB beat windows | −0.70 to +0.05 s around the R-peak | −0.25 to +0.50 s, as for MIT-BIH |
| Test set | DS2 plus paced record 104 | standard DS2 |
| Classes scored | N, S, V, F, Q | N, S, V, F |
| Early stopping and class weights | on the test set | on held-out training data |
| Settings | partly different for the two protocols | the same for both |
| Normalisation | 0–1 per record | z-score per beat |

## What this means for the findings

| Finding in the paper | With the revised code |
|---|---|
| All four models lose a large part of their macro-F1 on unseen patients | Holds. The drop is 0.32 to 0.37 (paper: 0.24 to 0.32) |
| Supraventricular beats are hit hard, most become normal beats | Holds for the F1 of all models. Most missed S beats are still called normal |
| MS-ResNet+RR has the best inter-patient macro-F1 and S-class F1 | Does not hold. XGBoost has both |
| Ventricular beats degrade severely | Only for MS-ResNet+RR (0.96 to 0.83). The tree models lose 0.01 to 0.03 |

Macro-F1 values are not directly comparable between the two versions, because the paper averages five classes and this repository four. Please use the numbers in this repository for comparisons.
