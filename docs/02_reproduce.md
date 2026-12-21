# 2 · Reproduce

## Without any data

```bash
make check     # 33 published values recomputed from results/paper, exit code 1 on any difference
make test      # tests, including all 8 configurations on small synthetic records
make figures   # docs/images/gap.png and confusion.png
```

## With the PhysioNet records

```bash
make data                                                         # data/mitdb, data/svdb
python scripts/run.py --protocol inter --model trees              # corrected pipeline is the default
python scripts/run.py --protocol inter --model ms-resnet
python scripts/run.py --protocol intra --model ms-resnet
python scripts/run.py --pipeline paper --protocol inter --model ms-resnet
```

Each run prints the class counts and one summary line per model, and writes `results/<pipeline>/<model>_<protocol>.json` with the confusion matrix. Extracted beats are cached in `data/cache/`. Use `--rebuild` after changing the extraction code.

The published deep runs took 60 minutes (inter) and 33 minutes (intra) on a T4 GPU.

## On Colab or Kaggle

Turn on a T4 GPU (and Internet on Kaggle), then run these cells:

```python
!git clone https://github.com/siamEEE/ecg-intra-inter-patient-gap
%cd ecg-intra-inter-patient-gap
!pip -q install -r requirements.txt
!python scripts/download_data.py
```

```python
!python scripts/run.py --protocol inter --model trees
!python scripts/run.py --protocol intra --model trees
!python scripts/run.py --protocol inter --model ms-resnet
!python scripts/run.py --protocol intra --model ms-resnet
```

## Check an existing beat array

```bash
python scripts/check_alignment.py X_ds2.npy
```

It reports how many beats have their QRS near sample 90, where the R-peak should be.

## Alignment figure

```bash
python scripts/make_figures.py data/mitdb/100
```
