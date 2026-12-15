"""Organizer-side: predictions along whole trips, for the viewer and the GIF.

Demo trips are trips of the held-out ships (never in train, never in test)
from the training period, so nothing here reveals a test label. Each trip
is cut at 5 %, 10 %, ..., 95 % of its duration; the sample submission,
trained on the full training set, predicts every cut.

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
from benchmark_utils.metric import TIME_EDGES  # noqa: E402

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
    cong = F.congestion(s, None)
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
    data = AISData(
        s.select(cols).to_pandas(), pts.to_pandas(), cong.to_pandas()
    )

    from solvers.hgb_factorized import FactorizedHGB  # noqa: E402

    meta = load_meta(DATA_HOME / "real" / "meta")
    model = FactorizedHGB(meta).fit(load_split(DATA_HOME / "real" / "train"))
    P = model.predict(data)  # (n, K, B)
    classes = meta["classes"]

    # full tracks (organizer data), every 10 min
    out_trips = []
    sd = s.select("sample_id", "trip", "frac", "t_cut", "y_port", "y_hours",
                  "crew_dest", "crew_eta_h")
    idx = {sid: i for i, sid in enumerate(data.samples["sample_id"])}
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
        steps = []
        for c in (
            sd.filter(pl.col("trip") == r["trip"])
            .sort("frac")
            .iter_rows(named=True)
        ):
            if c["sample_id"] not in idx:
                continue
            p = P[idx[c["sample_id"]]]
            pk = p.sum(1)
            top = np.argsort(-pk)[:6]
            steps.append(
                dict(
                    frac=c["frac"],
                    t=(c["t_cut"] - r["t_dep"]) / 3600,
                    hours_left=round(c["y_hours"], 2),
                    top=[[int(k), round(float(pk[k]), 4)] for k in top],
                    p_true=round(float(pk[r["y_port"]]), 4),
                    when_true=[
                        round(float(x), 4)
                        for x in p[r["y_port"]] / max(pk[r["y_port"]], 1e-9)
                    ],
                    when_all=[round(float(x), 4) for x in p.sum(0)],
                    crew_dest=c["crew_dest"] or "",
                    crew_eta_h=None if c["crew_eta_h"] is None
                    else round(float(c["crew_eta_h"]), 1),
                )
            )
        out_trips.append(
            dict(
                ship_type=ships.filter(pl.col("mmsi") == r["mmsi"])[
                    "ship_type"
                ][0],
                src=int(r["src_class"]),
                dst=int(r["y_port"]),
                dur_h=round(r["dur_h"], 2),
                track=[
                    [
                        round(la, 4),
                        round(lo, 4),
                        round((t - r["t_dep"]) / 3600, 3),
                    ]
                    for la, lo, t in pos.select("lat", "lon", "t").iter_rows()
                ],
                steps=steps,
            )
        )
    land = json.loads((HERE / "assets" / "land_dk.geojson").read_text())
    res = dict(
        classes=[
            dict(
                id=int(c.class_id),
                kind=c.kind,
                name=c.name,
                lat=None if np.isnan(c.lat) else round(c.lat, 4),
                lon=None if np.isnan(c.lon) else round(c.lon, 4),
            )
            for c in classes.itertuples()
        ],
        time_edges=[float(x) if np.isfinite(x) else None for x in TIME_EDGES],
        trips=out_trips,
        land=land["geometry"],
    )
    (OUT / "demo.json").write_text(json.dumps(res, separators=(",", ":")))
    print(
        "demo trips",
        len(out_trips),
        "size KB",
        (OUT / "demo.json").stat().st_size // 1024,
    )


if __name__ == "__main__":
    main()
