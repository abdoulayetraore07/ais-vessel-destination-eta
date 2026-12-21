"""Synthetic dataset: no data needed, runs anywhere (smoke tests and CI).

Same tables, columns and types as ``Real``, with a learnable signal: each
ship sails a straight line at constant speed from an origin to one of a few
destinations, so the heading tells where it goes and distance / speed tells
when, and where it will be at each horizon (it stays at the destination
once arrived).
"""

import numpy as np
import pandas as pd
from benchopt import BaseDataset

from benchmark_utils.data import AISData, SHIP_TYPES, haversine_km
from benchmark_utils.metric import HORIZONS_H, TIME_EDGES

N_DEST = 6
N_PLACES = 4


def _km(lat, lon):
    """A local planar frame (km), good enough for synthetic data."""
    return ((np.asarray(lon) - 10.5) * 111.32 * np.cos(np.radians(56)),
            (np.asarray(lat) - 56.0) * 110.57)


def _simulate(n, rng, ship_pool, centers):
    rows, pts = [], []
    for i in range(n):
        k = rng.integers(N_DEST)
        la0, lo0 = 56 + rng.normal(0, 1.2), 11 + rng.normal(0, 2.5)
        la1, lo1 = centers[k]
        sog = rng.uniform(8, 16)
        total_h = haversine_km(la0, lo0, la1, lo1) / 1.852 / sog
        total_h = max(total_h, 1.0)
        u = rng.uniform(0.1, 0.9)
        elapsed = u * total_h
        y_hours = (1 - u) * total_h * rng.lognormal(0, 0.1)
        dts = -np.arange(0, min(elapsed, 24), 0.5)[::-1]
        f = (elapsed + dts) / total_h
        lat, lon = la0 + f * (la1 - la0), lo0 + f * (lo1 - lo0)
        x, y = _km(lat, lon)
        fh = np.minimum((elapsed + HORIZONS_H) / total_h, 1.0)
        px, py = _km(la0 + fh * (la1 - la0), lo0 + fh * (lo1 - lo0))
        pos = {f"pos_x_{h}h": px[j] for j, h in enumerate(HORIZONS_H)}
        pos.update({f"pos_y_{h}h": py[j] for j, h in enumerate(HORIZONS_H)})
        pos.update({f"pos_ok_{h}h": bool(rng.random() > 0.03)
                    for h in HORIZONS_H})
        cog = (np.degrees(np.arctan2((lo1 - lo0) * np.cos(np.radians(56)),
                                     la1 - la0)) + 360) % 360
        sid = f"s{rng.integers(1 << 40):010x}"
        pts.append(pd.DataFrame({
            "sample_id": sid, "dt_h": dts.astype(np.float32),
            "lat": lat.astype(np.float32), "lon": lon.astype(np.float32),
            "sog": np.float32(sog), "cog": np.float32(cog),
            "heading": np.float32(cog), "nav": np.int8(1),
            "x_km": x.astype(np.float32), "y_km": y.astype(np.float32)}))
        rows.append(dict(
            sample_id=sid, ship_id=rng.choice(ship_pool),
            ship_type=rng.choice(SHIP_TYPES[:3]), length=rng.uniform(60, 300),
            width=rng.uniform(10, 40), draught_dep=rng.uniform(4, 12),
            src_class=int(rng.integers(N_DEST)), elapsed_h=elapsed,
            hour=int(rng.integers(24)), weekday=int(rng.integers(7)),
            n_points=len(dts), y_port=int(k), y_hours=y_hours,
            # the crew: right 70 % of the time, an ETA in 80 % of the cases
            crew_dest="PORT " + "ABCDEFGHIJ"[
                k if rng.random() < 0.7 else rng.integers(N_DEST)],
            crew_eta_h=(y_hours * rng.lognormal(0, 0.3)
                        if rng.random() < 0.8 else np.nan), **pos))
    s = pd.DataFrame(rows)
    return AISData(s, pd.concat(pts, ignore_index=True))


class Dataset(BaseDataset):

    name = "Simulated"

    requirements = ["pyarrow"]

    parameters = {"n_samples": [600]}
    test_config = {"n_samples": 150}

    def get_data(self):
        rng = np.random.default_rng(self.get_seed())
        centers = [(56 + 2.5 * np.sin(a), 11 + 5 * np.cos(a))
                   for a in np.linspace(0, 2 * np.pi, N_DEST, endpoint=False)]
        ships = [f"ship{i}" for i in range(max(self.n_samples // 4, 12))]
        n_test = self.n_samples // 4
        train = _simulate(self.n_samples, rng, ships, centers)
        # day of the cut since the start of the training period (train
        # only): it turns on the forward-chaining CV, whose first fold
        # trains on 2/5 of the period, too few for the tiny test config
        if self.n_samples >= 400:
            train.samples["cv_day"] = np.sort(
                rng.integers(0, 150, len(train.samples)))
        public = _simulate(n_test, rng, ships + ["new1", "new2"], centers)
        private = _simulate(n_test, rng, ships, centers).drop_targets()
        classes = pd.DataFrame({
            "class_id": np.arange(N_DEST), "kind": "berth",
            "name": [f"Port {k}" for k in range(N_DEST)],
            "lat": [c[0] for c in centers], "lon": [c[1] for c in centers],
            "x_km": _km([c[0] for c in centers], [c[1] for c in centers])[0],
            "y_km": _km([c[0] for c in centers], [c[1] for c in centers])[1],
            "n_train": 0})
        places = pd.DataFrame({"place": np.arange(N_PLACES), "kind": "berth",
                               "lat": 56.0, "lon": 11.0,
                               "x_km": _km(56.0, 11.0)[0],
                               "y_km": _km(56.0, 11.0)[1]})
        meta = {"classes": classes, "places": places, "time_edges": TIME_EDGES}
        return dict(train=train, public=public, private=private, meta=meta)
