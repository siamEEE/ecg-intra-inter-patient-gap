import numpy as np
from conftest import write_record

from ecg_gap import data
from ecg_gap.beats import extract_record, rr_features
from ecg_gap.config import DS1, DS2
from ecg_gap.features import GROUPS, extract_features


def test_split_is_record_disjoint():
    assert len(DS1) == len(DS2) == 22 and not set(DS1) & set(DS2)
    assert not {"102", "104", "107", "217"} & set(DS1 + DS2)


def test_rr_features():
    r = np.array([0, 360, 720, 900, 1440])                      # third beat comes early
    rr = rr_features(r, 360)
    assert np.allclose(rr[1], [1.0, 0.5, 1.0, 1.0]) and np.allclose(rr[2], [0.5, 1.5, 2.5 / 3, 0.6])


def test_r_peak_sits_at_sample_90(tmp_path):
    """At both sampling rates, with a rhythm note in front of the beats."""
    for fs in (360, 128):
        write_record(tmp_path, f"r{fs}", fs, ["N"] * 30)
        X, y, rr = extract_record(tmp_path / f"r{fs}")
        assert X.shape == (28, 270) and len(y) == len(rr) == 28
        assert np.abs(X.argmax(1) - 90).max() <= 2
        assert np.allclose(X.mean(1), 0, atol=1e-4) and np.allclose(X.std(1), 1, atol=1e-3)


def test_paced_beats_count_for_rr_but_are_not_kept(tmp_path):
    r = write_record(tmp_path, "p", 360, ["N", "N", "/", "N", "N"])
    X, y, rr = extract_record(tmp_path / "p")
    assert y.tolist() == [0, 0] and np.isclose(rr[1, 0], (r[3] - r[2]) / 360)


def test_selection_data_is_held_out(mini_data):
    train, test = data.load(mini_data)
    rec = np.concatenate([train["record"], test["record"]])
    fit, sel, te = data.split("inter", train, test)
    a, b, c = (set(rec[i]) for i in (fit, sel, te))
    assert not (a & b or a & c or b & c) and len(b) >= 4
    fit, sel, te = data.split("intra", train, test)
    assert set(rec[fit]) & set(rec[te])                         # the overlap this study measures
    assert not set(fit) & set(te) and not set(sel) & set(te) and not set(fit) & set(sel)


def test_feature_vector_has_45_columns(mini_data):
    test = data.load(mini_data)[1]
    F = extract_features(test["X"][:50], test["rr"][:50], n_jobs=1)
    assert F.shape == (50, 45) == (50, sum(GROUPS.values())) and np.isfinite(F).all()
