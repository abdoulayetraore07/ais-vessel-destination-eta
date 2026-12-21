"""Organizer-side: scenarios along whole trips, for the viewer and the GIF.

Demo trips are trips of the held-out ships (never in train, never in test)
from the training period, so nothing here reveals a test label. Each trip
is cut at 5 %, 10 %, ..., 95 % of its duration; the sample submission (B5),
trained on the full training set, gives its 25 scenarios at every cut, with
the true positions at the six horizons and the score of the cut.

    python make_demo.py WORK OUT DATA_HOME  ->  OUT/demo.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

WORK, OUT, DATA_HOME = map(Path, sys.argv[1:4])
N_TRIPS = int(sys.argv[4]) if len(sys.argv) > 4 else 40
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pipeline"))
sys.path.insert(0, str(HERE.parent / "benchmark"))
sys.argv = [sys.argv[0], str(WORK), str(OUT)]
import features as F  # noqa: E402
from benchmark_utils.data import AISData, load_meta, load_split  # noqa: E402
from benchmark_utils.metric import (HORIZONS_H, energy_score,  # noqa: E402
                                    positions)

FRACS = np.round(np.arange(0.05, 0.96, 0.05), 2)


def pick_trips(demo, n, seed=0):
    """A varied set: at most 3 trips per destination, longer than 3 h."""
    rng = np.random.default_rng(seed)
    d = demo.filter(pl.col("dur_h") >= 3).with_columns(
        pl.Series("r", rng.random(demo.filter(pl.col("dur_h") >= 3).height))
    )
    d = d.sort("r").with_columns(
        pl.col("r").rank("ordinal").over("y_port").alias("k")
    )
    return d.filter(pl.col("k") <= 3).sort("r").head(n).drop("r", "k")


def main():
    demo = pick_trips(pl.read_parquet(WORK / "trips_demo.parquet"), N_TRIPS)
    demo = demo.with_row_index("trip")
    cuts = (
        demo.join(pl.DataFrame({"frac": FRACS}), how="cross")
        .with_columns(
            (
                pl.col("t_dep")
                + pl.col("frac") * (pl.col("t_arr") - pl.col("t_dep"))
            )
            .round()
            .cast(pl.Int64)
            .alias("t_cut")
        )
        .with_columns(
            ((pl.col("t_arr") - pl.col("t_cut")) / 3600).alias("y_hours"),
            ((pl.col("t_cut") - pl.col("t_dep")) / 3600).alias("elapsed_h"),
        )
    )
    ships = pl.read_parquet(WORK / "ships.parquet")
    s = F.make_samples(cuts, ships, "demo").with_columns(
        pl.concat_str(
            [pl.col("sample_id"), pl.col("frac").cast(pl.String)]
        ).alias("sample_id")
    )
    pts = F.points_for(s)
    npts = pts.group_by("sample_id").len().rename({"len": "n_points"})
    s = s.join(npts, on="sample_id", how="inner")
    s = s.join(F.crew_inputs(F.crew_reference(s)), on="sample_id", how="left")
    cols = [
        "sample_id",
        "ship_id",
        "ship_type",
        "length",
        "width",
        "draught_dep",
        "src_class",
        "elapsed_h",
        "hour",
        "weekday",
        "n_points",
        "crew_dest",
        "crew_eta_h",
    ]
    tg = F.targets_for(s)
    s = s.join(tg, on="sample_id", how="inner")
    data = AISData(s.select(cols).to_pandas(), pts.to_pandas())
    Y, ok = positions(s.select(tg.columns).to_pandas())

    from benchmark_utils.port_track import PortThenTrack  # noqa: E402

    class SeaLane(PortThenTrack):  # = benchmark/solvers/sea_lane.py
        match, tau, stratified = "kinematic", 8.0, True

    meta = load_meta(DATA_HOME / "real" / "meta")
    model = SeaLane(meta).fit(load_split(DATA_HOME / "real" / "train"))
    X = model.predict(data)  # (n, 25, 6, 2) km
    P = model.predict_proba(data).sum(2)  # (n, K) next stop
    es = energy_score(Y, X, ok)
    classes = meta["classes"]

    out_trips = []
    sd = s.select("sample_id", "trip", "frac", "t_cut", "y_port", "y_hours",
                  "crew_dest", "crew_eta_h")
    idx = {sid: i for i, sid in enumerate(data.samples["sample_id"])}
    r1 = lambda a: np.round(np.asarray(a, float), 1).tolist()  # noqa: E731
    for r in demo.iter_rows(named=True):
        b = r["mmsi"] % F.NB
        pos = (
            pl.read_parquet(WORK / "pos_comm" / f"b{b}.parquet")
            .filter(pl.col("mmsi") == r["mmsi"])
            .with_columns(pl.col("ts").dt.epoch("s").alias("t"))
            .filter(pl.col("t").is_between(r["t_dep"], r["t_arr"]))
            .sort("t")
            .with_columns((pl.col("t") // 600).alias("g"))
            .group_by("g", maintain_order=True)
            .first()
        )
        tx, ty = F.to_km(pos["lat"].to_numpy(), pos["lon"].to_numpy())
        steps = []
        for c in (sd.filter(pl.col("trip") == r["trip"]).sort("frac")
                  .iter_rows(named=True)):
            if c["sample_id"] not in idx:
                continue
            i = idx[c["sample_id"]]
            top = np.argsort(-P[i])[:4]
            steps.append(dict(
                frac=c["frac"],
                t=round((c["t_cut"] - r["t_dep"]) / 3600, 3),
                hours_left=round(c["y_hours"], 2),
                scen=[[r1(p) for p in sc] for sc in X[i]],
                truth=[r1(p) for p in Y[i]],
                ok=[bool(v) for v in ok[i]],
                es=round(float(es[i]), 3),
                top=[[int(k), round(float(P[i, k]), 3)] for k in top],
                crew_dest=c["crew_dest"] or "",
                crew_eta_h=None if c["crew_eta_h"] is None
                else round(float(c["crew_eta_h"]), 1),
            ))
        out_trips.append(dict(
            ship_type=ships.filter(pl.col("mmsi") == r["mmsi"])[
                "ship_type"][0],
            src=int(r["src_class"]),
            dst=int(r["y_port"]),
            dur_h=round(r["dur_h"], 2),
            track=[[round(float(a), 2), round(float(b_), 2),
                    round((t - r["t_dep"]) / 3600, 3)]
                   for a, b_, t in zip(tx, ty, pos["t"].to_list())],
            steps=steps,
        ))
    land = json.loads((HERE.parent / "starting_kit_assets"
                       / "land_km.geojson").read_text())
    res = dict(
        classes=[
            dict(id=int(c.class_id), kind=c.kind, name=c.name,
                 x=None if np.isnan(c.x_km) else round(float(c.x_km), 1),
                 y=None if np.isnan(c.y_km) else round(float(c.y_km), 1))
            for c in classes.itertuples()
        ],
        horizons=[int(h) for h in HORIZONS_H],
        trips=out_trips,
        land=land["geometry"],
    )
    (OUT / "demo.json").write_text(json.dumps(res, separators=(",", ":")))
    print("demo trips", len(out_trips), "size KB",
          (OUT / "demo.json").stat().st_size // 1024)


if __name__ == "__main__":
    main()
