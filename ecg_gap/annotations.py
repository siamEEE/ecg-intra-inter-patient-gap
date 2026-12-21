"""Two readers for MIT-BIH annotation files: the official one and the original one."""
import numpy as np
import wfdb

# Code table used by the original run. Codes 7-9 are permuted relative to the WFDB
# table, which is harmless here because J, A and S all map to AAMI class S.
# Code 38 ('f', fusion of paced and normal) is missing, so those beats are dropped.
LEGACY_CODES = {1: "N", 2: "L", 3: "R", 4: "a", 5: "V", 6: "F", 7: "A", 8: "a",
                9: "J", 10: "E", 11: "j", 12: "/", 13: "Q", 34: "e", 35: "S"}


def read_wfdb(path):
    """Sample positions and symbols from the official WFDB reader."""
    ann = wfdb.rdann(str(path), "atr")
    return np.asarray(ann.sample), list(ann.symbol)


def read_legacy(path):
    """The hand-written parser from the original notebook, logic unchanged.

    KNOWN BUG, kept on purpose: code 63 (AUX, a text note such as "(N") is not
    handled. The note's length and its characters are added to the running sample
    counter, so every beat after a note is shifted. MIT-BIH records open with a
    rhythm note, so the shift starts at the first beat. In record 100 it is 555
    samples (1.54 s). See docs/03_known_issues.md.
    """
    data = open(f"{path}.atr", "rb").read()
    samples, symbols = [], []
    i = pos = 0
    while i < len(data) - 1:
        word = data[i] + (data[i + 1] << 8)
        i += 2
        code, delta = word >> 10, word & 0x03FF
        if code == 59:                                   # SKIP: 32-bit interval follows
            if i + 3 < len(data):
                pos += ((data[i] + (data[i + 1] << 8)) * 65536
                        + data[i + 2] + (data[i + 3] << 8))
                i += 4
        elif code == 60:                                 # NUM, wrongly treated as a text note
            pos += delta
            skip = 0
            if i + 1 < len(data):
                skip = data[i] + (data[i + 1] << 8)
                i += 2
            i += skip + skip % 2
        else:                                            # AUX (63) falls through to here
            pos += delta
            if code <= 49:
                samples.append(pos)
                symbols.append(LEGACY_CODES.get(code, "?"))
    return np.array(samples, dtype=np.int64), symbols


READERS = {"wfdb": read_wfdb, "legacy": read_legacy}
