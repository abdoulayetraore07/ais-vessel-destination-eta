"""The data a submission receives, and helpers to turn it into arrays.

A split (train, a CV fold, a test set) is an :class:`AISData` with two
tables sharing the ``sample_id`` key, one sample per ship at sea at a
cut time:

- ``samples``: one row per trip and cut time. Train trips are cut once,
  uniformly over the trip; test trips are cut at calendar snapshots (random
  instants at which the ship is at sea, one per ship). Columns:
  ``sample_id``, ``ship_id`` (anonymous, stable across splits),
  ``ship_type``, ``length``, ``width`` (m), ``draught_dep``
  (m, at departure when known), ``src_class`` (where the trip started: a
  port or an entry of the covered area, same ids as the destinations),
  ``elapsed_h`` (hours since departure), ``hour`` and ``weekday`` at the
  cut, ``n_points``, ``crew_dest``, ``crew_eta_h``; in train also the targets:
  ``pos_x_{h}h``, ``pos_y_{h}h`` (km, position h hours after the cut, h in
  ``HORIZONS_H``; frozen at the arrival point once arrived),
  ``pos_ok_{h}h`` (False in a radio gap of more than 2 h: not scored),
  and ``y_port``, ``y_hours`` (next stop and hours left, the targets of the
  optional table).
- ``points``: the observed track up to the cut, oldest first, every 10 min
  over the last 6 h and every 30 min before (at most 96 points). Columns:
  ``sample_id``, ``dt_h`` (hours before the cut, <= 0), ``x_km``,
  ``y_km`` (UTM 32N in km, minus 500 and 6200), ``lat``, ``lon``,
  ``sog`` (knots), ``cog``, ``heading`` (degrees), ``nav`` (status code).

``meta`` (given to ``get_model``) holds ``classes`` (destination table:
``class_id``, ``kind`` in berth / gate / other, ``name``, ``lat``,
``lon``, ``x_km``, ``y_km``),
``places`` (the ports and anchorages found in the data) and
``time_edges``.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

NAV_CODES = {0: "unknown", 1: "under way (engine)", 2: "at anchor",
             3: "moored", 4: "restricted manoeuvrability",
             5: "constrained by draught", 6: "not under command",
             7: "under way (sailing)", 8: "aground"}
SHIP_TYPES = ["Cargo", "Tanker", "Passenger", "Other"]


@dataclass
class AISData:
    samples: pd.DataFrame
    points: pd.DataFrame

    def __len__(self):
        return len(self.samples)

    def subset(self, idx):
        """Rows ``idx`` (positions) of samples, with their points."""
        s = self.samples.iloc[idx].reset_index(drop=True)
        keep = set(s["sample_id"])
        p = self.points[self.points["sample_id"].isin(keep)]
        return AISData(s, p.reset_index(drop=True))

    def drop_targets(self):
        cols = [c for c in self.samples
                if c in ("y_port", "y_hours") or c.startswith("pos_")]
        return AISData(self.samples.drop(columns=cols), self.points)

    # ---- helpers -----------------------------------------------------------
    def last_point(self):
        """The last observed report of each sample, aligned with samples."""
        last = (self.points.sort_values(["sample_id", "dt_h"])
                .groupby("sample_id").tail(1).set_index("sample_id"))
        return last.loc[self.samples["sample_id"]].reset_index()

    def sequences(self, max_len=96, cols=("dt_h", "lat", "lon", "sog", "cog",
                                          "heading", "nav")):
        """Padded array (n, max_len, len(cols)) of the most recent points,
        right-aligned (the cut is the last step), and a boolean mask."""
        n = len(self.samples)
        pos = pd.Series(np.arange(n), index=self.samples["sample_id"])
        p = self.points.sort_values(["sample_id", "dt_h"])
        p = p.groupby("sample_id").tail(max_len)
        i = pos.loc[p["sample_id"]].to_numpy()
        rank = p.groupby("sample_id").cumcount(ascending=False).to_numpy()
        j = max_len - 1 - rank
        X = np.zeros((n, max_len, len(cols)), dtype=np.float32)
        M = np.zeros((n, max_len), dtype=bool)
        X[i, j] = p[list(cols)].fillna(0).to_numpy(dtype=np.float32)
        M[i, j] = True
        return X, M


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))


def bearing_deg(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    y = np.sin(lon2 - lon1) * np.cos(lat2)
    x = (np.cos(lat1) * np.sin(lat2)
         - np.sin(lat1) * np.cos(lat2) * np.cos(lon2 - lon1))
    return (np.degrees(np.arctan2(y, x)) + 360) % 360


def tabular_features(data, classes):
    """A simple feature table: last report, ship, trip, and the distance and
    heading alignment to every destination with coordinates."""
    s, last = data.samples, data.last_point()
    f = pd.DataFrame({
        "lat": last["lat"], "lon": last["lon"], "sog": last["sog"],
        "cog_sin": np.sin(np.radians(last["cog"].fillna(0))),
        "cog_cos": np.cos(np.radians(last["cog"].fillna(0))),
        "nav": last["nav"],
        "elapsed_h": s["elapsed_h"], "hour": s["hour"],
        "weekday": s["weekday"], "length": s["length"], "width": s["width"],
        "draught_dep": s["draught_dep"], "src_class": s["src_class"],
        "ship_type": pd.Categorical(s["ship_type"].where(
            s["ship_type"].isin(SHIP_TYPES), "Other"),
            categories=SHIP_TYPES).codes,
    })
    if "crew_eta_h" in s:  # the crew's ETA, hours from the cut (or NaN)
        f["crew_eta_h"] = s["crew_eta_h"].to_numpy(float)
    # mean speed over the last 2 h, a proxy for the planned speed
    p = data.points
    recent = p[p["dt_h"] >= -2].groupby("sample_id")["sog"].mean()
    f["sog_2h"] = recent.reindex(s["sample_id"]).to_numpy()
    lat, lon = f["lat"].to_numpy(), f["lon"].to_numpy()
    cog = last["cog"].fillna(0).to_numpy()
    c = classes.dropna(subset=["lat", "lon"])
    extra = {}
    for k, la, lo in c[["class_id", "lat", "lon"]].itertuples(index=False):
        extra[f"d_{k}"] = haversine_km(lat, lon, la, lo)
        extra[f"a_{k}"] = np.cos(np.radians(bearing_deg(lat, lon, la, lo)
                                            - cog))
    return pd.concat([f, pd.DataFrame(extra, index=f.index)], axis=1)


# v2 also had a ``congestion`` table (ships stopped at each place at the
# cut): it dated a sample to about 3 h (a clock), so v3 drops it.
SPLIT_TABLES = ("samples", "points")


def load_split(path):
    """Read one split directory (``samples/points.parquet``)."""
    from pathlib import Path
    path = Path(path)
    return AISData(*(pd.read_parquet(path / f"{t}.parquet")
                     for t in SPLIT_TABLES))


def save_split(data, path):
    from pathlib import Path
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    for t in SPLIT_TABLES:
        getattr(data, t).to_parquet(path / f"{t}.parquet", index=False,
                                    compression="zstd")


def load_meta(path):
    """Destination classes, places and time grid."""
    from pathlib import Path
    from .metric import TIME_EDGES
    path = Path(path)
    return {"classes": pd.read_parquet(path / "classes.parquet"),
            "places": pd.read_parquet(path / "places.parquet"),
            "time_edges": TIME_EDGES}
