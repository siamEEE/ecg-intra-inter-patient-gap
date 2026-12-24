# 2 · Reproduce

## Without any data

```bash
make check     # recompute every reported metric from results/*.json, exit code 1 on any difference
make test      # tests, including all configurations on small synthetic records
make figures   # docs/images
```

## With the PhysioNet records

```bash
make data                                              # data/mitdb, data/svdb
python scripts/run.py --protocol inter --model trees
python scripts/run.py --protocol intra --model trees
python scripts/run.py --protocol inter --model ms-resnet
python scripts/run.py --protocol intra --model ms-resnet
```

Each run prints the class counts and one summary line per model, and writes `results/<model>_<protocol>.json` with the confusion matrix. Extracted beats are cached in `data/cache/`. Use `--rebuild` after changing the extraction code.

| Run on Kaggle (T4 GPU) | Time |
|---|---|
| Tree models, per protocol | 10 min |
| MS-ResNet+RR, inter-patient | 33 min |
| MS-ResNet+RR, intra-patient | 65 min |

The full log is in [`results/run_log.txt`](../results/run_log.txt).

## On Colab or Kaggle

Turn on a T4 GPU (and Internet on Kaggle), then run:

```python
%cd /tmp
!git clone https://github.com/siamEEE/ecg-intra-inter-patient-gap
%cd /tmp/ecg-intra-inter-patient-gap
!pip -q install -r requirements.txt
!python scripts/download_data.py
```

```python
!python -u scripts/run.py --protocol inter --model trees
!python -u scripts/run.py --protocol intra --model trees
!python -u scripts/run.py --protocol inter --model ms-resnet
!python -u scripts/run.py --protocol intra --model ms-resnet
```
