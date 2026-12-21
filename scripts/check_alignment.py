"""Are the beats in an array cut around their R-peaks?

    python scripts/check_alignment.py X_ds2.npy

For each beat, takes the steepest slope (the QRS) and reports how many beats have it
within 50 ms of sample 90. Record 100 gives 100 % with the official annotation reader and
40 % with the original parser. A QRS at a random position gives about 14 %.
"""
import sys

import numpy as np

PRE_R, NEAR = 90, 18


def qrs_near_r(X):
    d = np.abs(np.diff(np.asarray(X, dtype=np.float64), axis=1))
    d = np.stack([np.convolve(row, np.ones(9) / 9, mode="same") for row in d])
    return float(np.mean(np.abs(d.argmax(1) - PRE_R) <= NEAR))


if __name__ == "__main__":
    X = np.load(sys.argv[1], mmap_mode="r")
    if len(X) > 20000:
        X = X[np.sort(np.random.default_rng(0).choice(len(X), 20000, replace=False))]
    share = qrs_near_r(X)
    print(f"{share:.1%} of {len(X):,} beats have the QRS within 50 ms of sample {PRE_R}: "
          + ("aligned" if share > 0.8 else "NOT aligned" if share < 0.6 else "unclear, plot a few beats"))
