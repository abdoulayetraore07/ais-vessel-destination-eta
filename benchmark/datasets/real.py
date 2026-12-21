"""Real dataset: ``prepare`` builds the splits, ``get_data`` only loads them.

Participants:

    benchopt prepare benchmark -d Real

downloads the prepared data (train, public test with labels, private test
without labels; about 25 MB) from ``data_release/`` of the repository
clone, or else from ``DATA_URL``.

Organizers (``AIS_SOURCE`` set):

    AIS_SOURCE=<organizer output> benchopt prepare benchmark -d Real

The raw data are the AIS reports of the Danish Maritime Authority (several
GB per day): the organizer pipeline (``pipeline/`` in the repository) turns
six months of them into trips cut at a random time, the folder
``AIS_SOURCE`` points to. ``prepare`` then:

- copies the training split (targets in ``samples``);
- splits the test trips between a **public** set (targets shipped, scored
  as ``nll_public``) and a **private** set (no targets, scored by the
  scoring program), at random by ship, so that the two sets are independent
  samples of the same months;
- writes the private targets, with each sample's region (A: ship seen in
  training, B: new ship), to ``get_data_path("reference")``, which the
  bundle ships in the phase ``reference_data``, read only by the scoring
  program.

Contains data from the Danish Maritime Authority, used in accordance with
the conditions for the use of Danish public data.
"""

import hashlib
import os
import shutil
from pathlib import Path

import pandas as pd
from benchopt import BaseDataset
from benchopt.config import get_data_path

from benchmark_utils.baselines import crew_class
from benchmark_utils.data import load_meta, load_split, save_split

SALT = "ais-public-private-2026"
# Prepared participant data (no private labels), built by
# tools/make_data_release.py and versioned in data_release/.
DATA_URL = os.environ.get(
    "AIS_DATA_URL",
    "https://github.com/abdoulayetraore07/ais-vessel-destination-eta"
    "/raw/main/data_release/ais_where_when_data.zip")


def _is_public(ship_id):
    h = hashlib.sha256(f"{SALT}{ship_id}".encode()).hexdigest()
    return int(h[:8], 16) % 2 == 0


class Dataset(BaseDataset):

    name = "Real"

    requirements = ["pyarrow"]

    def prepare(self):
        if "AIS_SOURCE" not in os.environ:
            return self._download()
        src = Path(os.environ["AIS_SOURCE"])
        root, ref = get_data_path("real"), get_data_path("reference")
        root.mkdir(parents=True, exist_ok=True)
        ref.mkdir(parents=True, exist_ok=True)

        train = load_split(src / "train")
        save_split(train, root / "train")

        test = load_split(src / "test")
        labels = pd.read_parquet(src / "private" / "labels.parquet")
        s = test.samples.merge(labels, on="sample_id", validate="1:1")
        pub = s["ship_id"].map(_is_public).to_numpy()
        public = test.subset(pub.nonzero()[0])
        tcols = ["y_port", "y_hours"]
        tcols += [c for c in labels if c.startswith("pos_")]
        public.samples = public.samples.merge(
            labels[["sample_id", *tcols]], on="sample_id")
        private = test.subset((~pub).nonzero()[0])
        save_split(public, root / "public")
        save_split(private, root / "private")
        cols = ["sample_id", *tcols, "region"]
        cols += [c for c in ("snap",) if c in s]
        r = (s.loc[~pub, cols].set_index("sample_id")
             .loc[private.samples["sample_id"]].reset_index())
        if "crew_dest" in private.samples:
            n_cls = len(pd.read_parquet(src / "classes.parquet"))
            r["crew_class"] = crew_class(train.samples, private.samples,
                                         n_cls)
        r.to_parquet(ref / "private.parquet", index=False)
        # Public labels too (they are public): the scoring program scores
        # the average of the fold models' predictions on both test sets.
        rp = (s.loc[pub, ["sample_id", *tcols, "region"]]
              .set_index("sample_id").loc[public.samples["sample_id"]]
              .reset_index())
        if "crew_dest" in public.samples:
            rp["crew_class"] = crew_class(train.samples, public.samples,
                                          n_cls)
        rp.to_parquet(ref / "public.parquet", index=False)

        meta = root / "meta"
        meta.mkdir(exist_ok=True)
        cls = pd.read_parquet(src / "classes.parquet")
        cls[["class_id", "kind", "name", "lat", "lon", "x_km", "y_km",
             "n_train"]].to_parquet(
            meta / "classes.parquet", index=False)
        places = pd.read_parquet(src / "places_raw.parquet")
        places[["place", "kind", "lat", "lon", "x_km", "y_km"]].to_parquet(
            meta / "places.parquet", index=False)
        if (src / "README.md").exists():
            shutil.copy(src / "README.md", root / "README.md")

    def _download(self):
        import io
        import urllib.request
        import zipfile
        root = get_data_path("real")
        root.mkdir(parents=True, exist_ok=True)
        # A clone of the repository already holds the zip: use it (this
        # also works while the repository is private).
        local = (Path(__file__).resolve().parents[2] / "data_release"
                 / "ais_where_when_data.zip")
        if local.exists() and "AIS_DATA_URL" not in os.environ:
            print(f"[Real] extracting {local}")
            zipfile.ZipFile(local).extractall(root)
            return
        print(f"[Real] downloading {DATA_URL}")
        with urllib.request.urlopen(DATA_URL) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(root)

    def get_data(self):
        root = get_data_path("real")
        if not (root / "train" / "samples.parquet").exists():
            # Fail if the data has not been prepared. Use --force to bypass
            # an eventual cache.
            raise SystemExit(f"[Real] no data at {root}. Run "
                             "`benchopt prepare benchmark -d Real --force`.")
        return dict(train=load_split(root / "train"),
                    public=load_split(root / "public"),
                    private=load_split(root / "private"),
                    meta=load_meta(root / "meta"))
