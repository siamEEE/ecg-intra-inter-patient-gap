"""Build, cache and split the beat arrays for one pipeline."""
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .beats import extract
from .config import SEED


def svdb_records(data):
    return sorted(p.stem for p in (Path(data) / "svdb").glob("*.hea"))


def load(pipe, data="data", rebuild=False):
    """Returns (train, test); each is a dict with X, y, rr, record. Cached in data/cache."""
    cache = Path(data) / "cache" / f"{pipe.name}.npz"
    if rebuild or not cache.exists():
        mit = Path(data) / "mitdb"
        a = extract(pipe.train_records, mit, pipe)
        b = extract(svdb_records(data), Path(data) / "svdb", pipe)
        train = [np.concatenate(p) for p in zip(a, b)]
        test = extract(pipe.test_records, mit, pipe)
        cache.parent.mkdir(parents=True, exist_ok=True)
        names = ("X", "y", "rr", "record")
        np.savez(cache, **{f"train_{k}": v for k, v in zip(names, train)},
                 **{f"test_{k}": v for k, v in zip(names, test)})
    z = np.load(cache)
    return tuple({k: z[f"{part}_{k}"] for k in ("X", "y", "rr", "record")} for part in ("train", "test"))


def split(pipe, protocol, train, test):
    """Row masks (fit, select, test) over the pooled beats [train, test].

    inter: whole records on each side.   intra: random 80/20 over beats.
    select: the test rows in the paper pipeline, held-out training rows otherwise.
    """
    y = np.concatenate([train["y"], test["y"]])
    rec = np.concatenate([train["record"], test["record"]])
    rows = np.arange(len(y))
    if protocol == "inter":
        fit, te = rows[:len(train["y"])], rows[len(train["y"]):]
    else:
        fit, te = train_test_split(rows, test_size=0.2, stratify=y, random_state=SEED)
    if pipe.select_on == "test":
        return fit, te, te
    if protocol == "inter":                      # 20 % of the training patients
        a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(fit, groups=rec[fit]))
        return fit[a], fit[b], te
    a, b = train_test_split(fit, test_size=0.1, stratify=y[fit], random_state=SEED)
    return a, b, te
