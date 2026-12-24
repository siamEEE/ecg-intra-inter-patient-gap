"""Train and evaluate one configuration.

    python scripts/run.py --protocol inter --model trees
    python scripts/run.py --protocol inter --model ms-resnet

Writes results/<model>_<protocol>.json with the confusion matrix and all metrics.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ecg_gap import data                                         # noqa: E402
from ecg_gap.config import CLASSES, SEED                         # noqa: E402
from ecg_gap.metrics import from_confusion                       # noqa: E402


def trees():
    from lightgbm import LGBMClassifier
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    return {
        "random-forest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED),
        "xgboost": XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1, tree_method="hist",
                                 n_jobs=-1, random_state=SEED),
        "lightgbm": LGBMClassifier(n_estimators=400, n_jobs=-1, random_state=SEED, verbose=-1)}


def tree_weights(y):
    """Per-beat weights: square root of the balanced class weights."""
    return np.sqrt(len(y) / (len(CLASSES) * np.maximum(np.bincount(y, minlength=len(CLASSES)), 1)))[y]


def save(model, protocol, y, pred, extra):
    cm = confusion_matrix(y, pred, labels=range(len(CLASSES)))
    m = from_confusion(cm)
    row = dict(protocol=protocol, model=model, classes=CLASSES, confusion=cm.tolist(),
               accuracy=round(m["accuracy"], 4), macro_f1=round(m["macro_f1"], 4), kappa=round(m["kappa"], 4),
               mcc=round(m["mcc"], 4), f1={c: round(v, 4) for c, v in zip(CLASSES, m["f1"])}, **extra)
    out = ROOT / "results" / f"{model}_{protocol}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text("{\n" + ",\n".join(f' "{k}": {json.dumps(v)}' for k, v in row.items()) + "\n}\n")
    print(f"{model:14s} {protocol}  acc {m['accuracy']*100:.2f}  macro-F1 {m['macro_f1']:.4f}  "
          + "  ".join(f"{c} {v:.3f}" for c, v in zip(CLASSES, m["f1"])))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", choices=["intra", "inter"], default="inter")
    ap.add_argument("--model", choices=["trees", "ms-resnet"], default="trees")
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--epochs", type=int, help="override the recipe (smoke tests)")
    ap.add_argument("--rebuild", action="store_true", help="extract the beats again")
    a = ap.parse_args()

    train, test = data.load(a.data, a.rebuild)
    for name, part in (("training", train), ("test", test)):
        n = np.bincount(part["y"], minlength=len(CLASSES))
        print(f"{name:9s}" + "".join(f"  {c}={v:,}" for c, v in zip(CLASSES, n)) + f"  total={n.sum():,}")
    fit, select, te = data.split(a.protocol, train, test)
    X, y, rr = (np.concatenate([train[c], test[c]]) for c in ("X", "y", "rr"))
    t0 = time.time()

    if a.model == "trees":
        from sklearn.preprocessing import StandardScaler
        from ecg_gap.features import extract_features
        feats = extract_features(X, rr)
        scaler = StandardScaler().fit(feats[fit])
        feats = scaler.transform(feats)
        for name, clf in trees().items():
            clf.fit(feats[fit], y[fit], sample_weight=tree_weights(y[fit]))
            save(name, a.protocol, y[te], clf.predict(feats[te]), {})
    else:
        import torch
        from ecg_gap import training as T
        from ecg_gap.model import MSResNetRR
        recipe = T.Recipe(epochs=a.epochs) if a.epochs else T.Recipe()
        T.seed_everything()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = MSResNetRR(len(CLASSES)).to(device)
        take = lambda idx: (X[idx], y[idx], rr[idx])             # noqa: E731
        epoch, sel = T.fit(net, take(fit), take(select), recipe, device)
        save("ms-resnet", a.protocol, y[te], T.predict(net, *take(te), device),
             dict(best_epoch=epoch, selection_macro_f1=round(sel, 4), selected_on="validation"))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
