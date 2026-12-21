"""README figures (docs/images).

    python scripts/make_figures.py                       results figures
    python scripts/make_figures.py data/mitdb/100        also the alignment figure from record 100
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
import numpy as np                                               # noqa: E402
from matplotlib.colors import LinearSegmentedColormap            # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ecg_gap.config import CLASSES, FS, POST_R, PRE_R            # noqa: E402

PAPER, OUT = ROOT / "results" / "paper", ROOT / "docs" / "images"
INTRA, INTER = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({
    "font.size": 11, "axes.titleweight": "bold", "axes.labelcolor": INK, "axes.edgecolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlesize": 12, "axes.titlelocation": "left",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight"})


def table(name):
    return list(csv.DictReader(open(PAPER / name)))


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
    m = table("models.csv")
    f = {r["protocol"]: r for r in table("per_class_f1.csv") if r["model"] == "MS-ResNet+RR"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5), gridspec_kw={"wspace": 0.32})
    dumbbell(ax[0], [r["model"] for r in m], [float(r["intra_macro_f1"]) for r in m],
             [float(r["inter_macro_f1"]) for r in m], "Macro-F1, four models")
    names = ["N  normal", "S  supraventricular", "V  ventricular", "F  fusion", "Q  paced / unknown"]
    dumbbell(ax[1], names, [float(f["intra"][c]) for c in CLASSES], [float(f["inter"][c]) for c in CLASSES],
             "F1 per class, MS-ResNet+RR")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=2)
    save(fig, "gap.png")


def confusion():
    cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", "#9cc4f3", "#257de0", "#0b3a75"])
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.9), gridspec_kw={"wspace": 0.18})
    for ax, p, title in zip(axes, ("intra", "inter"), ("Intra-patient", "Inter-patient")):
        cm = np.array([[int(r[c]) for c in CLASSES] for r in table(f"confusion_{p}.csv")])
        share = cm / cm.sum(1, keepdims=True)
        ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{share[i, j]:.0%}\n{cm[i, j]:,}", ha="center", va="center", fontsize=9,
                        color="white" if share[i, j] > 0.45 else INK)
        ax.set_xticks(range(5), CLASSES, color=INK); ax.set_yticks(range(5), CLASSES, color=INK)
        ax.set_xticks(np.arange(-0.5, 5), minor=True); ax.set_yticks(np.arange(-0.5, 5), minor=True)
        ax.grid(False); ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False)
        ax.set(title=title, xlabel="Predicted class", ylabel="True class")
    save(fig, "confusion.png")


def alignment(path):
    """The same labelled beats, located by the two annotation readers."""
    import wfdb
    from ecg_gap.annotations import read_legacy, read_wfdb
    from ecg_gap.config import AAMI
    x = wfdb.rdrecord(str(path), channels=[0]).p_signal[:, 0]
    pos = {}
    for key, reader in (("wfdb", read_wfdb), ("legacy", read_legacy)):
        p, s = reader(path)
        pos[key] = np.array([q for q, c in zip(p, s) if c in AAMI])
    k = 10
    t0 = pos["wfdb"][k] - 300
    t = (np.arange(t0, t0 + 1300) - t0) / FS
    fig = plt.figure(figsize=(11, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.55, wspace=0.16)
    ax = fig.add_subplot(gs[0, :])
    ax.plot(t, x[t0:t0 + 1300], color=INK2, lw=1.2)
    for key, c, label in (("wfdb", INTRA, "true position"), ("legacy", INTER, "position used")):
        a = (pos[key][k] - t0) / FS
        ax.axvspan(a - PRE_R / FS, a + POST_R / FS, color=c, alpha=0.16, lw=0)
        ax.axvline(a, color=c, lw=2)
        ax.text(a + 0.03, 1.32, f"beat {k + 1}, {label}", fontsize=10, va="top")
    a, b = ((pos[key][k] - t0) / FS for key in ("wfdb", "legacy"))
    ax.annotate("", (b, -0.95), (a, -0.95), arrowprops=dict(arrowstyle="->", color=INK, lw=1.3))
    ax.text((a + b) / 2, -0.9, f"{pos['legacy'][k] - pos['wfdb'][k]} samples = {b - a:.2f} s", ha="center", va="bottom", fontsize=10)
    ax.set(title="Record 100: one labelled beat and its 270-sample window", xlabel="Time (s)", ylabel="mV",
           xlim=(0, t[-1]), ylim=(-1.1, 1.4))
    ms = np.arange(-PRE_R, POST_R) / FS * 1000
    for i, (key, c, title) in enumerate((("wfdb", INTRA, "Official reader: windows centred on the R-peak"),
                                         ("legacy", INTER, "Original parser: windows land anywhere"))):
        ax = fig.add_subplot(gs[1, i])
        for r in pos[key][5:65]:
            ax.plot(ms, x[r - PRE_R:r + POST_R], color=c, lw=0.7, alpha=0.35)
        ax.axvline(0, color=INK, lw=1, ls="--")
        ax.set(title=title, xlabel="Time from the assumed R-peak (ms), 60 beats", ylabel="mV" if i == 0 else "", ylim=(-1.1, 1.4))
    save(fig, "alignment.png")


if __name__ == "__main__":
    gap()
    confusion()
    if len(sys.argv) > 1:
        alignment(Path(sys.argv[1]))
