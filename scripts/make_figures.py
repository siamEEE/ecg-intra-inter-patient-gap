"""README figures (docs/images), drawn from results/*.json."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
import numpy as np                                               # noqa: E402
from matplotlib.colors import LinearSegmentedColormap            # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ecg_gap.config import CLASSES                               # noqa: E402

OUT = ROOT / "docs" / "images"
MODELS = {"random-forest": "Random Forest", "xgboost": "XGBoost", "lightgbm": "LightGBM", "ms-resnet": "MS-ResNet+RR"}
INTRA, INTER = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({
    "font.size": 11, "axes.titleweight": "bold", "axes.labelcolor": INK, "axes.edgecolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlesize": 12, "axes.titlelocation": "left",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight"})


def result(model, protocol):
    return json.loads((ROOT / "results" / f"{model}_{protocol}.json").read_text())


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)


def dumbbell(ax, labels, a, b, title):
    y = np.arange(len(labels))[::-1]
    ax.hlines(y, b, a, color="#c9c9c9", lw=3, zorder=1)
    ax.scatter(a, y, s=95, color=INTRA, edgecolor="white", lw=2, zorder=3, label="Intra-patient (same patients in training and test)")
    ax.scatter(b, y, s=95, color=INTER, edgecolor="white", lw=2, zorder=3, label="Inter-patient (unseen patients)")
    for yi, p, q in zip(y, a, b):
        ax.text(p + 0.028, yi, f"{p:.2f}", va="center", fontsize=10)
        ax.text(q - 0.028, yi, f"{q:.2f}", va="center", ha="right", fontsize=10)
    ax.set_yticks(y, labels, color=INK)
    ax.set(xlim=(0, 1.1), ylim=(-0.6, len(labels) - 0.4), title=title, xlabel="F1")
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.grid(axis="y", visible=False)
    ax.tick_params(length=0)


def gap():
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"wspace": 0.32})
    for a, title, value in ((ax[0], "Macro-F1", lambda r: r["macro_f1"]),
                            (ax[1], "F1 of supraventricular beats (S)", lambda r: r["f1"]["S"])):
        dumbbell(a, list(MODELS.values()), [value(result(m, "intra")) for m in MODELS],
                 [value(result(m, "inter")) for m in MODELS], title)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2)
    save(fig, "gap.png")


def confusion():
    """Inter-patient confusion matrices of the best tree model and of the network."""
    cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", "#9cc4f3", "#257de0", "#0b3a75"])
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.5), gridspec_kw={"wspace": 0.22})
    n = len(CLASSES)
    for ax, m in zip(axes, ("xgboost", "ms-resnet")):
        cm = np.array(result(m, "inter")["confusion"])
        share = cm / cm.sum(1, keepdims=True)
        ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{share[i, j]:.0%}\n{cm[i, j]:,}", ha="center", va="center", fontsize=10,
                        color="white" if share[i, j] > 0.45 else INK)
        ax.set_xticks(range(n), CLASSES, color=INK); ax.set_yticks(range(n), CLASSES, color=INK)
        ax.set_xticks(np.arange(-0.5, n), minor=True); ax.set_yticks(np.arange(-0.5, n), minor=True)
        ax.grid(False); ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False)
        ax.set(title=f"{MODELS[m]}, inter-patient", xlabel="Predicted class", ylabel="True class")
    save(fig, "confusion.png")


if __name__ == "__main__":
    gap()
    confusion()
