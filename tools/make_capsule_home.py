"""Time capsule: a data home whose *private* set is a later test set.

After the competition, rebuild a test set from data sailed after the
submissions (``pipeline/`` with ``AIS_CAPSULE``), then:

    python tools/make_capsule_home.py COMPETITION_HOME CAPSULE_OUT NEW_HOME

NEW_HOME holds the competition's train and public sets, and the capsule
trips as the private set with their labels in ``reference/``. Running the
ingestion and scoring programs on a final submission with
``BENCHOPT_DATA_HOME=NEW_HOME`` gives its ``es_private`` on ships at sea
at instants that did not exist when it was submitted.
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmark"))

from benchmark_utils.data import load_split, save_split  # noqa: E402


def main(home, capsule, new):
    shutil.copytree(home / "real", new / "real", dirs_exist_ok=True)
    # The public labels stay those of the competition.
    shutil.copytree(home / "reference", new / "reference", dirs_exist_ok=True)
    test = load_split(capsule / "test")
    save_split(test, new / "real" / "private")
    labels = pd.read_parquet(capsule / "private" / "labels.parquet")
    labels = labels.set_index("sample_id").loc[test.samples["sample_id"]]
    labels.reset_index().to_parquet(new / "reference" / "private.parquet")
    print(f"capsule: {len(test)} trips, regions "
          f"{labels['region'].value_counts().to_dict()}")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
