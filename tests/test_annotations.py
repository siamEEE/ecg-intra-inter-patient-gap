import numpy as np
from conftest import write_record

from ecg_gap.annotations import read_legacy, read_wfdb

SYM = list("NNANVNNFNN")


def beats(reader, path):
    pos, sym = reader(path)
    keep = [i for i, s in enumerate(sym) if s in "NAVFa"]
    return np.array(pos)[keep], [sym[i].upper() for i in keep]


def test_wfdb_reader_returns_true_positions(tmp_path):
    r = write_record(tmp_path, "a", 360, SYM)
    pos, sym = beats(read_wfdb, tmp_path / "a")
    assert (pos == r).all() and sym == SYM


def test_legacy_reader_is_correct_without_text_notes(tmp_path):
    r = write_record(tmp_path, "b", 360, SYM, note="")
    pos, sym = beats(read_legacy, tmp_path / "b")
    assert (pos == r).all() and sym == SYM


def test_legacy_reader_shifts_every_beat_after_a_rhythm_note(tmp_path):
    """Documents known issue 1: labels and intervals survive, positions do not."""
    r = write_record(tmp_path, "c", 360, SYM)
    pos, sym = beats(read_legacy, tmp_path / "c")
    shift = pos - r
    assert sym == SYM
    assert (np.diff(pos) == np.diff(r)).all()
    assert (shift == shift[0]).all() and shift[0] == 555
