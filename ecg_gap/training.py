"""Training loop of MS-ResNet+RR: asymmetric focal loss, dynamic class weights, MixUp."""
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from imblearn.over_sampling import SMOTE
from scipy.signal import resample
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset

from .config import BEAT_LEN, SEED
from .features import scale_rr


@dataclass(frozen=True)
class Recipe:
    epochs: int = 150
    patience: int = 30
    batch: int = 128
    lr: float = 5e-4
    weight_decay: float = 3e-4
    weight_cap: float = 20.0
    momentum: float = 0.85
    mixup_alpha: float = 0.5
    smote_f: int = 4000           # F beats after SMOTE, training partition only
    augment: str = "full"         # "full" or "light"
    scale_rr: bool = True
    unit_range: bool = True       # beats live in [0, 1] (paper) or are z-scored (corrected)


# The two published deep runs did not share one recipe (docs/03_known_issues.md, item 5).
INTER = Recipe()
INTRA = Recipe(epochs=80, patience=15, weight_cap=15.0, augment="light", scale_rr=False)


def seed_everything(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def smote_fusion(X, y, rr, target):
    """Oversample class F only. Waveform and RR are interpolated together."""
    n = int((y == 3).sum())
    if not 6 <= n < target:
        return X, y, rr
    Z, y = SMOTE(sampling_strategy={3: target}, k_neighbors=5, random_state=SEED).fit_resample(np.hstack([X, rr]), y)
    return Z[:, :BEAT_LEN].astype(np.float32), y, Z[:, BEAT_LEN:].astype(np.float32)


class Beats(Dataset):
    def __init__(self, X, y, rr, recipe, train=False):
        self.X, self.y = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long)
        self.rr = torch.as_tensor(scale_rr(rr) if recipe.scale_rr else rr, dtype=torch.float32)
        self.recipe, self.train = recipe, train

    def __len__(self):
        return len(self.y)

    def _augment(self, x):
        if self.recipe.augment == "light":
            return torch.roll(x * random.uniform(0.95, 1.05), random.randint(-3, 3))
        if random.random() > 0.6:
            x = x + torch.randn_like(x) * 0.008
        if random.random() > 0.6:
            x = x * (0.92 + random.random() * 0.16)
        if random.random() > 0.7:
            x = torch.roll(x, random.randint(-5, 5))
        if random.random() > 0.6:                          # mild time-scale change, +-8 %
            b = resample(resample(x.numpy().astype(np.float64), int(BEAT_LEN * random.uniform(0.92, 1.08))), BEAT_LEN)
            if self.recipe.unit_range:
                b = (b - b.min()) / (np.ptp(b) + 1e-10)
            x = torch.as_tensor(b, dtype=torch.float32)
        return x.clamp(0, 1) if self.recipe.unit_range else x

    def __getitem__(self, i):
        x = self._augment(self.X[i]) if self.train else self.X[i]
        return x.unsqueeze(0), self.rr[i], self.y[i]


def focal_loss(logits, y, w, gamma=4):
    """Weighted cross-entropy; samples with p <= 0.5 get the (1 - p)^gamma factor."""
    ce = F.cross_entropy(logits, y, weight=w, reduction="none")
    p = torch.exp(-ce)
    return torch.where(p > 0.5, ce, (1 - p) ** gamma * ce).mean()


def mixup_loss(model, x, rr, y, w, alpha):
    lam, j = np.random.beta(alpha, alpha), torch.randperm(len(y), device=y.device)
    soft = lam * F.one_hot(y, len(w)).float() + (1 - lam) * F.one_hot(y[j], len(w)).float()
    out = model(lam * x + (1 - lam) * x[j], rr)
    return out, -(soft * F.log_softmax(out, 1) * w).sum(1).mean()


def update_weights(w, y_true, y_pred, momentum):
    """Classes with a low F1 get a larger weight in the next epoch."""
    f1 = f1_score(y_true, y_pred, average=None, labels=range(len(w)), zero_division=0)
    inv = 1 / (f1 + 0.1)
    return momentum * w + (1 - momentum) * np.clip(inv / inv.mean(), 0.5, 15.0)


@torch.no_grad()
def predict(model, X, y, rr, recipe, device, batch=256):
    model.eval()
    loader = DataLoader(Beats(X, y, rr, recipe), batch_size=batch)
    return np.concatenate([model(x.to(device), r.to(device)).argmax(1).cpu().numpy() for x, r, _ in loader])


def fit(model, train, select, recipe, device, log=print):
    """Train on `train`; early stopping and class weights read `select`.

    The published runs passed the test set as `select`. The corrected pipeline
    passes held-out training patients. Returns the best epoch and its macro-F1.
    """
    X, y, rr = smote_fusion(*train, recipe.smote_f)
    k = model.head[-1].out_features
    n = np.maximum(np.bincount(y, minlength=k), 1)
    w = np.clip(n.sum() / (k * n), 1.0, recipe.weight_cap)
    w = w / w.min()
    loader = DataLoader(Beats(X, y, rr, recipe, train=True), batch_size=recipe.batch, shuffle=True,
                        num_workers=2, pin_memory=device.type == "cuda")
    opt = torch.optim.Adam(model.parameters(), lr=recipe.lr, weight_decay=recipe.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=40, T_mult=2, eta_min=recipe.lr / 200)
    best = (0, -1.0, None)
    for epoch in range(1, recipe.epochs + 1):
        model.train()
        wt = torch.as_tensor(w, dtype=torch.float32, device=device)
        for xb, rb, yb in loader:
            xb, rb, yb = xb.to(device), rb.to(device), yb.to(device)
            opt.zero_grad()
            if random.random() > 0.5:
                _, loss = mixup_loss(model, xb, rb, yb, wt, recipe.mixup_alpha)
            else:
                loss = focal_loss(model(xb, rb), yb, wt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        pred = predict(model, *select, recipe, device)
        f1 = f1_score(select[1], pred, average="macro", labels=range(k), zero_division=0)
        w = update_weights(w, select[1], pred, recipe.momentum)
        if f1 > best[1]:
            best = (epoch, f1, {n_: v.detach().cpu().clone() for n_, v in model.state_dict().items()})
        log(f"epoch {epoch:3d}  selection macro-F1 {f1:.4f}{'  *' if best[0] == epoch else ''}")
        if epoch - best[0] >= recipe.patience:
            break
    model.load_state_dict(best[2])
    return best[0], best[1]
