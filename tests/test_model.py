import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ecg_gap.metrics import from_confusion
from ecg_gap.model import MSResNetRR
from ecg_gap.training import smote_fusion, update_weights

ROOT = Path(__file__).resolve().parents[1]


def test_branch_sizes_match_fig_3():
    net, x, rr = MSResNetRR().eval(), torch.randn(2, 1, 270), torch.rand(2, 4)
    assert net.fine(x).shape == (2, 256) and net.coarse(x).shape == (2, 64) and net.rr(rr).shape == (2, 32)
    assert net.embed(x, rr).shape == (2, 352) and net(x, rr).shape == (2, 5)


def test_smote_touches_class_f_only():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(5), [200, 30, 40, 10, 20])
    X, y2, rr = smote_fusion(rng.normal(size=(300, 270)).astype("f4"), y, rng.random((300, 4), "f4"), 60)
    assert np.bincount(y2).tolist() == [200, 30, 40, 60, 20] and X.shape == (350, 270) and rr.shape == (350, 4)


def test_weak_classes_gain_weight():
    y = np.array([0, 0, 0, 1, 1, 1])
    w = update_weights(np.ones(2), y, np.array([0, 0, 0, 0, 0, 1]), 0.85)
    assert w[1] > w[0]


def test_metrics_against_sklearn():
    from sklearn import metrics as sk
    rng = np.random.default_rng(3)
    y, p = rng.integers(0, 5, 500), rng.integers(0, 5, 500)
    m = from_confusion(sk.confusion_matrix(y, p))
    assert np.isclose(m["macro_f1"], sk.f1_score(y, p, average="macro"))
    assert np.isclose(m["kappa"], sk.cohen_kappa_score(y, p)) and np.isclose(m["mcc"], sk.matthews_corrcoef(y, p))


@pytest.mark.parametrize("pipeline", ["paper", "corrected"])
@pytest.mark.parametrize("protocol", ["intra", "inter"])
@pytest.mark.parametrize("model", ["trees", "ms-resnet"])
def test_every_configuration_runs(mini_data, tmp_path, pipeline, protocol, model):
    """End to end on synthetic records. Checks the plumbing, says nothing about accuracy."""
    subprocess.run(["cp", "-r", str(ROOT / "ecg_gap"), str(ROOT / "scripts"), str(tmp_path)], check=True)
    subprocess.run([sys.executable, str(tmp_path / "scripts/run.py"), "--pipeline", pipeline, "--protocol", protocol,
                    "--model", model, "--data", str(mini_data), "--epochs", "1"], check=True)
    out = sorted((tmp_path / "results" / pipeline).glob("*.json"))
    assert len(out) == (3 if model == "trees" else 1)
    r = json.loads(out[0].read_text())
    assert len(r["confusion"]) == (5 if pipeline == "paper" else 4) and 0 <= r["macro_f1"] <= 1
