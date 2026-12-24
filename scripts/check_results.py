"""Recompute every reported metric from the confusion matrices in results/.

    python scripts/check_results.py      exits 1 if a value in results/ or in the README differs
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ecg_gap.config import CLASSES                               # noqa: E402
from ecg_gap.metrics import from_confusion                       # noqa: E402

MODELS = {"random-forest": "Random Forest", "xgboost": "XGBoost", "lightgbm": "LightGBM", "ms-resnet": "MS-ResNet+RR"}
readme = (ROOT / "README.md").read_text(encoding="utf-8")
passed, failed = 0, 0


def check(what, ok):
    global passed, failed
    passed, failed = passed + ok, failed + (not ok)
    if not ok:
        print("FAIL ", what)


support = {}
for model, name in MODELS.items():
    m = {}
    for p in ("intra", "inter"):
        r = json.loads((ROOT / "results" / f"{model}_{p}.json").read_text())
        cm = np.array(r["confusion"])
        m[p] = from_confusion(cm)
        for key in ("accuracy", "macro_f1", "kappa", "mcc"):
            check(f"{name} {p} {key}", abs(m[p][key] - r[key]) <= 5.1e-5)
        for i, c in enumerate(CLASSES):
            check(f"{name} {p} F1 {c}", abs(m[p]["f1"][i] - r["f1"][c]) <= 5.1e-5)
        check(f"{name} {p}: same test beats as the other models",
              support.setdefault(p, cm.sum(1).tolist()) == cm.sum(1).tolist())
    a, b = m["intra"], m["inter"]
    cells = [f"{100 * a['accuracy']:.2f}%", f"{a['macro_f1']:.4f}", f"{100 * b['accuracy']:.2f}%",
             f"{b['macro_f1']:.4f}", f"{a['macro_f1'] - b['macro_f1']:.3f}"]
    check(f"README results row: {name}", f"| {name} | " + " | ".join(cells) + " |" in readme)
    cells = [f"{a['f1'][i]:.2f} → {b['f1'][i]:.2f}" for i in range(len(CLASSES))]
    check(f"README class row: {name}", f"| {name} | " + " | ".join(cells) + " |" in readme)
    print(f"{name:14s} macro-F1 intra {a['macro_f1']:.4f}  inter {b['macro_f1']:.4f}")

print(f"{passed} of {passed + failed} checks pass")
sys.exit(1 if failed else 0)
