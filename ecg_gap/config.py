"""Every constant in one place, and the two pipelines this repository can run.

PAPER      the pipeline behind the published numbers, kept as it was run
CORRECTED  the same study with the extraction and selection problems fixed
           (docs/03_known_issues.md explains each difference)
"""
from dataclasses import dataclass

FS = 360                    # Hz, target sampling rate
PRE_R, POST_R = 90, 180     # window around the R-peak, in samples
BEAT_LEN = PRE_R + POST_R   # 270 samples = 0.75 s
SEED = 42
CLASSES = ["N", "S", "V", "F", "Q"]

# AAMI EC57 classes from MIT-BIH annotation symbols
AAMI = {"N": 0, "L": 0, "R": 0, "e": 0, "j": 0,
        "A": 1, "a": 1, "J": 1, "S": 1,
        "V": 2, "E": 2,
        "F": 3,
        "/": 4, "f": 4, "Q": 4}

# de Chazal et al. (2004) record split
DS1 = ("101 106 108 109 112 114 115 116 118 119 122 124 "
       "201 203 205 207 208 209 215 220 223 230").split()
DS2 = ("100 103 105 111 113 117 121 123 200 202 210 212 "
       "213 214 219 221 222 228 231 232 233 234").split()
PACED = "102 104 107 217".split()      # left out by de Chazal and by AAMI practice


@dataclass(frozen=True)
class Pipeline:
    name: str
    reader: str             # "legacy" (hand-written .atr parser) or "wfdb"
    resample: str           # how 128 Hz SVDB beats reach 270 samples
    norm: str               # "record_minmax" or "beat_zscore"
    train_records: tuple
    test_records: tuple
    select_on: str          # "test" or "validation": early stopping and class weights
    n_classes: int


PAPER = Pipeline(
    name="paper", reader="legacy", resample="window", norm="record_minmax",
    train_records=tuple(DS1 + ["102", "107", "217"]),
    test_records=tuple(DS2 + ["104"]),
    select_on="test", n_classes=5)

CORRECTED = Pipeline(
    name="corrected", reader="wfdb", resample="signal", norm="beat_zscore",
    train_records=tuple(DS1), test_records=tuple(DS2),
    select_on="validation", n_classes=4)

PIPELINES = {p.name: p for p in (PAPER, CORRECTED)}
