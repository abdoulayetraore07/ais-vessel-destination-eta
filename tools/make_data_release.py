"""Zip the participant data (no private labels) for the repository.

    BENCHOPT_DATA_HOME=... python tools/make_data_release.py
    -> ais_where_when_data.zip, to copy into ``data_release/`` and commit
       (the URL in benchmark/datasets/real.py).
"""
import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
home = Path(os.environ.get("BENCHOPT_DATA_HOME", ROOT / "benchmark/data"))
real = home / "real"
out = ROOT / "ais_where_when_data.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:   # parquet: zstd
    for f in sorted(real.rglob("*")):
        if f.is_file():
            z.write(f, f.relative_to(real))
assert not any("reference" in n for n in zipfile.ZipFile(out).namelist())
print(out, out.stat().st_size // 2**20, "MB")
