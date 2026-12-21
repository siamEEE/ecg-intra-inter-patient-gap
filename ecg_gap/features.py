"""The 45 hand-crafted features: 12 morphology, 12 wavelet, 9 STFT, 8 statistics, 4 RR."""
import numpy as np
import pywt
from joblib import Parallel, delayed
from scipy.signal import butter, filtfilt, spectrogram
from scipy.stats import kurtosis, skew

from .config import FS

GROUPS = {"morphology": 12, "wavelet": 12, "stft": 9, "statistics": 8, "rr": 4}
_B, _A = butter(2, [5 / (FS / 2), 15 / (FS / 2)], btype="band")       # Pan-Tompkins band


def _morphology(b):
    n = len(b)
    bp = filtfilt(_B, _A, b)
    sq = np.diff(bp, prepend=bp[0]) ** 2
    win = max(3, int(0.030 * FS))
    r = int(np.argmax(np.convolve(sq, np.ones(win) / win, mode="same")))
    amp = b[r]
    left, right = np.where(b[:r] < amp / 2)[0], np.where(b[r:] < amp / 2)[0]
    width = (right[0] + r - left[-1]) / FS * 1000 if len(left) and len(right) else 0.0
    return [amp, r / n, np.sum(b[max(0, r - 5):r + 5] ** 2),
            (b[r] - b[r - 8]) / 8 if r > 8 else 0.0,
            (b[r + 8] - b[r]) / 8 if r < n - 8 else 0.0,
            width,
            b[max(0, r - 15):r + 1].min(), b[r:r + 15].min(),
            b[int(0.55 * n):].max(), b[int(0.55 * n):int(0.80 * n)].mean(),
            b[:int(0.30 * n)].max(), np.abs(b).sum()]


def _wavelet(b):
    a4, d4, d3 = pywt.wavedec(b, "db4", level=4)[:3]
    out = []
    for c in (d3, d4, a4):
        e = np.sum(c ** 2) + 1e-10
        p = c ** 2 / e
        out += [e, -np.sum(p * np.log(p + 1e-10)), np.abs(c).mean(), c.std()]
    return out


def _stft(b):
    f, _, s = spectrogram(b, fs=FS, nperseg=64, noverlap=48, nfft=128)
    p = s.mean(axis=1)
    total = p.sum() + 1e-10
    bands = [(f >= lo) & (f < hi) for lo, hi in ((0.5, 5), (5, 15), (15, 40))]
    centre = np.sum(f * p) / total
    q = p / total
    return ([p[m].mean() for m in bands] + [p[m].sum() / total for m in bands]
            + [centre, np.sqrt(np.sum((f - centre) ** 2 * p) / total), -np.sum(q * np.log2(q + 1e-10))])


def _statistics(b):
    return [b.mean(), b.std(), skew(b), kurtosis(b), np.ptp(b), np.sqrt(np.mean(b ** 2)),
            np.abs(np.diff(b)).mean(), np.mean(b ** 2)]


def _chunk(X):
    return [_morphology(b) + _wavelet(b) + _stft(b) + _statistics(b) for b in X.astype(np.float64)]


def scale_rr(rr):
    """Clip and scale RR features to about [0, 1]."""
    out = np.array(rr, dtype=np.float32)
    out[:, :3] = np.clip(out[:, :3], 0.3, 2.5) / 2.5
    out[:, 3] = np.clip(out[:, 3], 0.2, 2.0) / 2.0
    return out


def extract_features(X, rr, n_jobs=-1):
    """(n, 270) beats and (n, 4) RR values -> (n, 45) features."""
    parts = Parallel(n_jobs=n_jobs)(delayed(_chunk)(X[i:i + 2000]) for i in range(0, len(X), 2000))
    morph = np.nan_to_num(np.array([row for p in parts for row in p], dtype=np.float32),
                          nan=0.0, posinf=0.0, neginf=0.0)
    return np.hstack([morph, scale_rr(rr)])
