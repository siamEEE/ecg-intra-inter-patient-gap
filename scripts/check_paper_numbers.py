"""Recompute the published numbers from the logged confusion matrices and beat counts.

    python scripts/check_paper_numbers.py      exits 1 if any value differs
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ecg_gap.config import CLASSES                               # noqa: E402
from ecg_gap.metrics import from_confusion                       # noqa: E402

PAPER = ROOT / "results" / "paper"
rows = []


def check(what, got, want, tol):
    ok = abs(got - want) <= tol + 1e-9
    rows.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {what:58s} {got:>12.4f} {want:>12.4f}")


def table(name):
    return list(csv.DictReader(open(PAPER / name)))


def confusion(protocol):
    return np.array([[int(r[c]) for c in CLASSES] for r in table(f"confusion_{protocol}.csv")])


print(f"      {'item':58s} {'recomputed':>12s} {'published':>12s}")
models = {r["model"]: r for r in table("models.csv")}
f1 = {(r["model"], r["protocol"]): r for r in table("per_class_f1.csv")}
counts = {r["set"]: r for r in table("beat_counts.csv")}
cm = {p: confusion(p) for p in ("intra", "inter")}

for name, r in counts.items():
    check(f"Table I    {name}: classes add up to the total", sum(int(r[c]) for c in CLASSES), int(r["total"]), 0)
for i, c in enumerate(CLASSES):
    check(f"Table I    test {c} beats = confusion-matrix row", cm["inter"][i].sum(),
          int(counts["test (DS2)"][c]), 0)
pool = sum(int(r["total"]) for r in counts.values())
check("Sec. III   intra test set = 20 % of all beats", cm["intra"].sum(), np.ceil(0.2 * pool), 0)

logged = {"intra": (0.8053, 0.8061), "inter": (0.4923, 0.4938)}
for p in ("intra", "inter"):
    m, r = from_confusion(cm[p]), models["MS-ResNet+RR"]
    check(f"Table III  MS-ResNet+RR {p} accuracy (%)", 100 * m["accuracy"], float(r[f"{p}_acc"]), 0.005)
    check(f"Fig. 4     MS-ResNet+RR {p} macro-F1", m["macro_f1"], float(r[f"{p}_macro_f1"]), 0.00005)
    for i, c in enumerate(CLASSES):
        check(f"Table IV   MS-ResNet+RR {p} F1 {c}", m["f1"][i], float(f1["MS-ResNet+RR", p][c]), 0.00005)
    check(f"run log    MS-ResNet+RR {p} kappa", m["kappa"], logged[p][0], 0.00005)
    check(f"run log    MS-ResNet+RR {p} MCC", m["mcc"], logged[p][1], 0.00005)

for name in ("Random Forest", "XGBoost", "LightGBM"):
    for p, tol in (("intra", 0.0006), ("inter", 0.006)):         # logged with 3 and 2 decimals
        mean = np.mean([float(f1[name, p][c]) for c in CLASSES])
        check(f"Fig. 4     {name} {p} macro-F1 from its class F1s", mean, float(models[name][f"{p}_macro_f1"]), tol)

check("Sec. IV    normal beats in the test set (%, 'roughly 87')", 100 * cm["inter"][0].sum() / cm["inter"].sum(), 87, 0.6)

print(f"\n{sum(rows)} of {len(rows)} items match")
sys.exit(0 if all(rows) else 1)
