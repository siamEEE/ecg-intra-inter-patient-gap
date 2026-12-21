"""Records -> 270-sample beats, labels and RR features."""
from fractions import Fraction
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import resample, resample_poly

from .annotations import READERS
from .config import AAMI, BEAT_LEN, FS, POST_R, PRE_R


def rr_features(r, fs):
    """[pre_rr, post_rr, local_avg, prematurity] in seconds, for beats 1 .. n-2.

    `r` must hold beats only. Non-beat marks have to be removed first, otherwise
    an interval is measured to a rhythm mark instead of to the previous beat.
    """
    rr = np.diff(r) / fs
    out = np.empty((max(len(r) - 2, 0), 4), dtype=np.float32)
    for k, i in enumerate(range(1, len(r) - 1)):
        local = rr[max(0, i - 8):i].mean()               # up to 8 intervals before the beat
        out[k] = rr[i - 1], rr[i], local, rr[i - 1] / (local + 1e-10)
    return out


def extract_record(path, pipe):
    """Beats, labels and RR features of one record under one pipeline."""
    rec = wfdb.rdrecord(str(path), channels=[0])
    x, fs = np.nan_to_num(rec.p_signal[:, 0].astype(np.float64)), rec.fs
    pos, sym = READERS[pipe.reader](path)

    keep = [i for i, s in enumerate(sym) if s in AAMI]    # step 1: beats only
    r, y = pos[keep], np.array([AAMI[sym[i]] for i in keep], dtype=np.int64)
    empty = np.empty((0, BEAT_LEN), np.float32), np.empty(0, np.int64), np.empty((0, 4), np.float32)
    if len(r) < 3:
        return empty
    rr = rr_features(r, fs)                               # step 2: RR on the clean sequence
    r, y = r[1:-1], y[1:-1]

    if pipe.resample == "signal" and fs != FS:            # step 3: resample, then cut
        f = Fraction(FS, int(round(fs)))
        x = resample_poly(x, f.numerator, f.denominator)
        r, fs = np.round(r * FS / fs).astype(np.int64), FS
    if pipe.norm == "record_minmax":
        if x.max() <= x.min():
            return empty
        x = (x - x.min()) / (x.max() - x.min())

    ok = (r - PRE_R >= 0) & (r + POST_R <= len(x)) & (y < pipe.n_classes)
    r, y, rr = r[ok], y[ok], rr[ok]
    if not len(r):
        return empty
    beats = x[r[:, None] + np.arange(-PRE_R, POST_R)]
    if fs != FS:                                          # original run: resample the cut window,
        beats = resample(beats, int(BEAT_LEN * FS / fs), axis=1)[:, :BEAT_LEN]   # keep the first 270

    if pipe.norm == "record_minmax":
        ok = np.ptp(beats, axis=1) >= 0.01                # original flat-beat rule
        beats, y, rr = beats[ok], y[ok], rr[ok]
    else:
        beats = (beats - beats.mean(1, keepdims=True)) / (beats.std(1, keepdims=True) + 1e-8)
    return beats.astype(np.float32), y, rr


def extract(records, folder, pipe):
    """Stack several records. Returns X, y, RR and the record name of every beat."""
    X, Y, RR, REC = [], [], [], []
    for name in records:
        b, y, rr = extract_record(Path(folder) / name, pipe)
        X.append(b); Y.append(y); RR.append(rr); REC += [f"{Path(folder).name}/{name}"] * len(y)
    return np.concatenate(X), np.concatenate(Y), np.concatenate(RR), np.array(REC)
