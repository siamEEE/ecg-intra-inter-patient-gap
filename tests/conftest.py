import sys
from pathlib import Path

import numpy as np
import pytest
import wfdb

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def write_record(folder, name, fs, symbols, note="(N", seed=0):
    """A small synthetic record: one narrow QRS per beat, a rhythm note in front."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    rr = np.where(np.isin(symbols, ["A", "V"]), 0.55, 0.85) + rng.normal(0, 0.01, len(symbols))
    r = np.round((1.0 + np.cumsum(rr)) * fs).astype(int)
    t = np.arange(r[-1] + 2 * fs)
    x = 0.02 * rng.normal(size=len(t))
    width = {"N": 0.012, "A": 0.012, "V": 0.040, "F": 0.026, "/": 0.008, "f": 0.015, "Q": 0.02}
    for p, s in zip(r, symbols):
        x += np.exp(-0.5 * ((t - p) / (width[s] * fs)) ** 2)
    wfdb.wrsamp(name, fs=fs, units=["mV"], sig_name=["MLII"], p_signal=x[:, None], fmt=["16"], write_dir=str(folder))
    pos, sym, aux = list(r), list(symbols), [""] * len(r)
    if note:
        pos, sym, aux = [18] + pos, ["+"] + sym, [note + "\x00"] + aux
    wfdb.wrann(name, "atr", np.array(pos), symbol=sym, aux_note=aux, write_dir=str(folder))
    return r


@pytest.fixture(scope="session")
def mini_data(tmp_path_factory):
    """Synthetic stand-ins for every MIT-BIH record and three SVDB records."""
    from ecg_gap.config import DS1, DS2, PACED
    root = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(1)
    for i, name in enumerate(DS1 + DS2 + PACED):
        p = [0.1, 0.05, 0.05, 0.05, 0.75] if name in PACED else [0.7, 0.12, 0.12, 0.06, 0.0]
        write_record(root / "mitdb", name, 360, rng.choice(["N", "A", "V", "F", "/"], 40, p=p), seed=i)
    for i in range(3):
        write_record(root / "svdb", str(800 + i), 128, rng.choice(["N", "A", "V"], 40, p=[0.6, 0.3, 0.1]),
                     note="", seed=100 + i)
    return root
