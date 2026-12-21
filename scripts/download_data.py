"""Download MIT-BIH (mitdb) and SVDB (svdb) from PhysioNet into data/. About 180 MB."""
import sys
from pathlib import Path

import wfdb

root = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
for db, n in (("mitdb", 48), ("svdb", 78)):
    folder = root / db
    if len(list(folder.glob("*.dat"))) >= n:
        print(f"{db}: already there")
        continue
    folder.mkdir(parents=True, exist_ok=True)
    wfdb.dl_database(db, dl_dir=str(folder))
    print(f"{db}: {len(list(folder.glob('*.dat')))} records")
