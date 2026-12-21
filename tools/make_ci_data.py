"""Write synthetic data in the layout of the prepared Real dataset.

CI cannot download six months of AIS data. This script writes the
``Simulated`` generator's output where ``benchopt prepare -d Real`` would
(``$BENCHOPT_DATA_HOME/real`` and ``/reference``), private labels and
regions included, so that CI runs the full bundle -> ingestion -> scoring
path with the Real dataset code.

    BENCHOPT_DATA_HOME=/tmp/ci-data python tools/make_ci_data.py
"""

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmark"))

from benchmark_utils.data import save_split  # noqa: E402
from datasets.simulated import N_DEST, _km, _simulate  # noqa: E402


def main():
    home = Path(os.environ.get("BENCHOPT_DATA_HOME", ROOT / "benchmark/data"))
    root, ref = home / "real", home / "reference"
    rng = np.random.default_rng(0)
    centers = [(56 + 2.5 * np.sin(a), 11 + 5 * np.cos(a))
               for a in np.linspace(0, 2 * np.pi, N_DEST, endpoint=False)]
    ships = [f"ship{i}" for i in range(60)]
    train = _simulate(400, rng, ships, centers)
    train.samples["cv_day"] = np.sort(rng.integers(0, 150, 400))
    public = _simulate(100, rng, ships + ["new1", "new2"], centers)
    private = _simulate(100, rng, ships + ["new3", "new4"], centers)
    save_split(train, root / "train")
    save_split(public, root / "public")
    tcols = ["sample_id", "y_port", "y_hours"] + [
        c for c in private.samples if c.startswith("pos_")]
    labels = private.samples[tcols].copy()
    seen = set(train.samples["ship_id"])
    labels["region"] = np.where(private.samples["ship_id"].isin(seen),
                                "A", "B")
    labels["snap"] = rng.integers(0, 10, len(labels))  # calendar snapshots
    from benchmark_utils.baselines import crew_class
    labels["crew_class"] = crew_class(train.samples, private.samples, N_DEST)
    save_split(private.drop_targets(), root / "private")
    ref.mkdir(parents=True, exist_ok=True)
    labels.to_parquet(ref / "private.parquet", index=False)
    lp = public.samples[tcols].copy()
    lp["region"] = np.where(public.samples["ship_id"].isin(seen), "A", "B")
    lp["crew_class"] = crew_class(train.samples, public.samples, N_DEST)
    lp.to_parquet(ref / "public.parquet", index=False)
    import pandas as pd
    meta = root / "meta"
    meta.mkdir(exist_ok=True)
    pd.DataFrame({"class_id": np.arange(N_DEST), "kind": "berth",
                  "name": [f"Port {k}" for k in range(N_DEST)],
                  "lat": [c[0] for c in centers],
                  "lon": [c[1] for c in centers],
                  "x_km": _km([c[0] for c in centers],
                              [c[1] for c in centers])[0],
                  "y_km": _km([c[0] for c in centers],
                              [c[1] for c in centers])[1],
                  "n_train": 0}).to_parquet(meta / "classes.parquet")
    pd.DataFrame({"place": np.arange(4), "kind": "berth", "lat": 56.0,
                  "lon": 11.0, "x_km": _km(56.0, 11.0)[0],
                  "y_km": _km(56.0, 11.0)[1]}).to_parquet(
        meta / "places.parquet")
    print(f"synthetic Real-layout data written to {home}")


if __name__ == "__main__":
    main()
