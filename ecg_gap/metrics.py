"""Everything the paper reports, computed from a confusion matrix (Eqs. 1-5)."""
import numpy as np


def from_confusion(cm):
    """Rows are true classes, columns are predictions."""
    cm = np.asarray(cm, dtype=np.float64)
    n, tp, true, pred = cm.sum(), np.diag(cm), cm.sum(1), cm.sum(0)
    precision = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    recall = np.divide(tp, true, out=np.zeros_like(tp), where=true > 0)
    s = precision + recall
    f1 = np.divide(2 * precision * recall, s, out=np.zeros_like(tp), where=s > 0)
    acc, chance = tp.sum() / n, (true @ pred) / n ** 2
    mcc_den = np.sqrt((n ** 2 - pred @ pred) * (n ** 2 - true @ true))
    return dict(accuracy=acc, precision=precision, recall=recall, f1=f1, macro_f1=f1.mean(),
                kappa=(acc - chance) / (1 - chance),
                mcc=(tp.sum() * n - true @ pred) / mcc_den if mcc_den else 0.0)
