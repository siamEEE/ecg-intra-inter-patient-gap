import numpy as np
from check_alignment import qrs_near_r
from conftest import write_record

from ecg_gap import data
from ecg_gap.beats import extract_record, rr_features
from ecg_gap.config import CORRECTED, DS1, DS2, PACED, PAPER
from ecg_gap.features import GROUPS, extract_features


def test_split_is_record_disjoint():
    for p in (PAPER, CORRECTED):
        assert not set(p.train_records) & set(p.test_records)
    assert len(DS1) == len(DS2) == 22 and not set(PACED) & set(DS1 + DS2)


def test_rr_features():
    r = np.array([0, 360, 720, 900, 1440])                      # third beat comes early
    rr = rr_features(r, 360)
    assert np.allclose(rr[1], [1.0, 0.5, 1.0, 1.0]) and np.allclose(rr[2], [0.5, 1.5, 2.5 / 3, 0.6])


def test_r_peak_sits_at_sample_90(tmp_path):
    for fs in (360, 128):
        write_record(tmp_path, f"r{fs}", fs, ["N"] * 30, note="(N" if fs == 360 else "")
        X, y, rr = extract_record(tmp_path / f"r{fs}", CORRECTED)
        assert X.shape == (28, 270) and len(y) == len(rr) == 28
        assert np.abs(X.argmax(1) - 90).max() <= 2 and qrs_near_r(X) > 0.95
        assert np.allclose(X.mean(1), 0, atol=1e-4) and np.allclose(X.std(1), 1, atol=1e-3)


def test_paper_pipeline_windows_are_not_centred(tmp_path):
    """Documents known issues 1 and 2."""
    write_record(tmp_path, "m", 360, ["N"] * 30)
    write_record(tmp_path, "s", 128, ["N"] * 30, note="")
    assert qrs_near_r(extract_record(tmp_path / "m", PAPER)[0]) < 0.5
    assert abs(np.median(extract_record(tmp_path / "s", PAPER)[0].argmax(1)) - 253) <= 2


def test_validation_patients_are_held_out(mini_data):
    train, test = data.load(CORRECTED, mini_data)
    rec = np.concatenate([train["record"], test["record"]])
    fit, sel, te = data.split(CORRECTED, "inter", train, test)
    a, b, c = (set(rec[i]) for i in (fit, sel, te))
    assert not (a & b or a & c or b & c) and len(b) >= 4
    fit, sel, te = data.split(CORRECTED, "intra", train, test)
    assert set(rec[fit]) & set(rec[te])                         # the leak the paper measures
    assert not set(fit) & set(te) and not set(sel) & set(te)


def test_feature_vector_has_45_columns(mini_data):
    X, y, rr, _ = (data.load(CORRECTED, mini_data)[1][k][:50] for k in ("X", "y", "rr", "record"))
    F = extract_features(X, rr, n_jobs=1)
    assert F.shape == (50, 45) == (50, sum(GROUPS.values())) and np.isfinite(F).all()
