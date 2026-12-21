"""Stage 2: places, gates, trips, cut samples, features, splits.

Reads WORK (from build_events.py), writes the challenge data to OUT:
  places.parquet        destination classes (berths + gates) with names
  train/  test/         samples.parquet (one row per trip cut),
                        points.parquet (the observed track up to the cut),
                        congestion.parquet (ships stopped per place at the cut)
  private/labels.parquet  test labels (never shipped to participants)
  reference/crew.parquet  crew-typed destination/ETA at the cut (human ref.)
All timestamps are made relative: participants see hours since departure,
hour of day and day of week, never the date.
"""

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

from voyages import (
    SECTOR_NAMES,
    assign_members,
    build_trips,
    cluster_places,
    gate_of,
    sector_gates,
)

import os  # noqa: E402

DATA_ROOT = Path(os.environ.get("AIS_DATA", "ais_data"))  # organizer data root
WORK = Path(sys.argv[1] if len(sys.argv) > 1 else str(DATA_ROOT / "work"))
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else str(DATA_ROOT / "challenge"))
COMPACT = Path(str(DATA_ROOT / "compact"))

# Organizer secret: with it, anyone could recompute the anonymous ids from
# public IMO numbers. Never commit it.
SALT = os.environ["AIS_SALT"]
TRAIN_END = datetime(2026, 11, 1)  # train trips arrive before this
TEST_START = datetime(2026, 11, 2)  # test snapshots start here
DATA_END = datetime(2026, 12, 12)  # last day of data (exclusive)
# Time capsule: AIS_CAPSULE=<the OUT of the competition build> rebuilds only
# a test set, from later data (AIS_TEST_START, AIS_DATA_END, ISO dates),
# with the ports, exits and classes of the competition frozen.
CAPSULE = os.environ.get("AIS_CAPSULE")
if CAPSULE:
    TEST_START = datetime.fromisoformat(os.environ["AIS_TEST_START"])
    DATA_END = datetime.fromisoformat(os.environ["AIS_DATA_END"])
MAX_H = 7 * 24
HELDOUT_SHIP_FRAC = 0.15  # ships removed from train (region B)
MIN_TRIPS_CLASS = 40  # rarer destinations -> OTHER
TIME_EDGES = [
    0,
    1,
    2,
    3,
    4,
    6,
    8,
    12,
    16,
    24,
    36,
    48,
    72,
    1e9,
]  # == metric.py (inf as 1e9)
SEED = 2026
MAX_TRIPS_SHIP_WEEK = 2  # scheduled ferries would dominate otherwise
# One test trip per ship: with several, the origin of a ship's next trip
# (its first track points, its src_class) gives away where the previous one
# ended. Measured on the first build: 63 % of the test trips had their
# destination among the origins of the same ship's other test trips, and
# exploiting it gained 0.25 nats. Train keeps all trips (labels are given).
ONE_TEST_TRIP_PER_SHIP = True
# How a trip is cut. v2 cut each trip uniformly between 10 % and 90 % of its
# duration: then the time left is always between 1/9 and 9 times the time
# elapsed, a bound that does not exist at sea (exploiting it gained 0.03 to
# 0.21 nats). v3 cuts like an operator looking at the sea:
# - test: calendar snapshots. Random instants, about one every SNAP_EVERY_H
#   hours; every (trip, instant) with the ship at sea is a candidate, and
#   each ship keeps one candidate at random. Long trips are met more often,
#   as at sea, and many ships share each instant (port-level counts).
# - train: each trip is cut once, uniformly over the whole trip.
# Either way the cut is at least MIN_ELAPSED_H after departure.
SNAP_EVERY_H = 4
MIN_ELAPSED_H = 0.25


def h01(s: str) -> float:
    return int(hashlib.sha256((SALT + s).encode()).hexdigest()[:8], 16) / 16**8


def epoch(dt):
    return int(dt.timestamp())


def norm_dest(e: pl.Expr) -> pl.Expr:
    return (
        e.str.to_uppercase()
        .str.replace_all(r"[^A-Z ]", " ")
        .str.replace_all(r"\s+", " ")
        .str.strip_chars()
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    ships = pl.read_parquet(WORK / "ships.parquet")
    stops_all = pl.read_parquet(WORK / "stops_all.parquet")
    exits = pl.read_parquet(WORK / "exits.parquet")
    comm = ships["mmsi"]

    # ---- places and gates are fitted on the training period only ----------
    t_train_end = epoch(TRAIN_END)
    st_comm = stops_all.filter(pl.col("mmsi").is_in(comm.implode()))
    st_tr = st_comm.filter(pl.col("t1") < t_train_end)
    if CAPSULE:
        places = pl.read_parquet(Path(CAPSULE) / "places_raw.parquet")
        pmem = pl.read_parquet(Path(CAPSULE) / "place_members.parquet")
        gates = pl.read_parquet(Path(CAPSULE) / "gates_raw.parquet")
    else:
        _, places, pmem = cluster_places(st_tr)
        gates = sector_gates(exits.filter(pl.col("t") < t_train_end))
    # assign every stop / exit (whole period) to the cluster of the nearest
    # training member, within the clustering radius
    stops_all = assign_members(stops_all, pmem, "place", 1.5)
    exits = gate_of(exits).with_columns(
        pl.when(pl.col("gate").is_in(gates["gate"].implode()))
        .then("gate")
        .otherwise(-1)
        .alias("gate")
    )
    pmem.write_parquet(OUT / "place_members.parquet")
    st_comm = stops_all.filter(pl.col("mmsi").is_in(comm.implode()))

    trips = build_trips(st_comm, places, exits)
    trips = trips.join(ships.select("mmsi", "imo"), on="mmsi")
    t_dep = pl.from_epoch("t_dep", time_unit="s")
    t_arr = pl.from_epoch("t_arr", time_unit="s")
    trips = trips.with_columns(t_dep.alias("dep_dt"), t_arr.alias("arr_dt"))
    train = trips.filter(pl.col("arr_dt") < TRAIN_END)
    # Every trip still under way after TEST_START is a candidate, whenever
    # it departed (train trips all arrived before TRAIN_END). Snapshot
    # instants stop MAX_H before DATA_END, so that every trip at sea at an
    # instant (MAX_H at most) ends inside the data: no window censoring.
    # (v3 kept trips departing after TEST_START and before DATA_END - MAX_H:
    # measured on the moving fleet at the test instants, 74 % eligible in
    # the first week, 66 % in the 5th and 5 % in the last one.)
    test = trips.filter(
        (pl.col("arr_dt") > TEST_START) & (pl.col("arr_dt") < DATA_END)
    )

    # ---- cap per ship and ISO week (ferries run the same route 5-20x/week) --
    n_before = (train.height, test.height)

    def cap(df):
        df = df.with_columns(
            pl.col("dep_dt").dt.truncate("1w").alias("_wk"),
            pl.Series("_r", rng.random(df.height)),
        )
        df = df.with_columns(
            pl.col("_r").rank("ordinal").over(["imo", "_wk"]).alias("_k")
        )
        return df.filter(pl.col("_k") <= MAX_TRIPS_SHIP_WEEK).drop(
            "_wk", "_r", "_k"
        )

    train, test = cap(train), cap(test)
    if ONE_TEST_TRIP_PER_SHIP:
        test = snapshot_pick(test, rng)
    print(
        "cap per ship-week: train",
        n_before[0],
        "->",
        train.height,
        "test",
        n_before[1],
        "->",
        test.height,
        flush=True,
    )

    # ---- held-out ships: region B ---------------------------------------
    imos = trips["imo"].unique().to_list()
    held = {i for i in imos if h01(f"ship{i}") < HELDOUT_SHIP_FRAC}
    # trips of held-out ships in the training period: never in train nor
    # test, they feed the demo viewer (organizer-side only)
    demo = train.filter(pl.col("imo").is_in(list(held)))
    train = train.filter(~pl.col("imo").is_in(list(held)))
    seen = set(train["imo"].unique().to_list())
    if CAPSULE:  # seen = in the competition's training set
        import hashlib

        ids = set(
            pl.read_parquet(Path(CAPSULE) / "train" / "samples.parquet")[
                "ship_id"
            ].to_list()
        )
        seen = {
            i
            for i in test["imo"].unique().to_list()
            if hashlib.sha256(f"{SALT}ship{i}".encode()).hexdigest()[:10]
            in ids
        }
    test = test.with_columns(
        pl.when(pl.col("imo").is_in(list(seen)))
        .then(pl.lit("A"))
        .otherwise(pl.lit("B"))
        .alias("region")
    )

    # ---- destination classes ------------------------------------------------
    if CAPSULE:
        classes = pl.read_parquet(Path(CAPSULE) / "classes.parquet")
        cid = {
            lo: c
            for lo, c in zip(classes["loc"].to_list(), classes["class_id"])
            if lo >= 0
        }
        other = int(classes.filter(pl.col("kind") == "other")["class_id"][0])
    else:
        counts = train.group_by("dst").len()
        keep = counts.filter(pl.col("len") >= MIN_TRIPS_CLASS)["dst"].to_list()
        classes = build_class_table(places, gates, keep, st_comm, train)
        cid = dict(
            zip(classes["loc"].to_list(), classes["class_id"].to_list())
        )
        other = int(classes["class_id"].max()) + 1
    classes = (
        classes
        if CAPSULE
        else pl.concat(
            [
                classes,
                pl.DataFrame(
                    {
                        "class_id": [other],
                        "loc": [-1],
                        "kind": ["other"],
                        "name": ["OTHER"],
                        "lat": [None],
                        "lon": [None],
                        "n_train": [0],
                    },
                    schema=classes.schema,
                ),
            ]
        )
    )

    def lab(df):
        return df.with_columns(
            pl.col("dst").replace_strict(cid, default=other).alias("y_port"),
            pl.col("src")
            .replace_strict(cid, default=other)
            .alias("src_class"),
        )

    train, test, demo = lab(train), lab(test), lab(demo)
    if not CAPSULE:
        demo.write_parquet(WORK / "trips_demo.parquet")

    # ---- one cut per trip ---------------------------------------------------
    def cuts(df):
        if "t_cut" not in df.columns:  # train: uniform over the trip
            u = rng.uniform(0.0, 1.0, df.height)
            m = MIN_ELAPSED_H * 3600
            df = df.with_columns(pl.Series("u", u)).with_columns(
                (
                    pl.col("t_dep") + m
                    + pl.col("u") * (pl.col("t_arr") - pl.col("t_dep") - m)
                )
                .round()
                .cast(pl.Int64)
                .alias("t_cut")
            )
        return (
            df.with_columns(
                ((pl.col("t_arr") - pl.col("t_cut")) / 3600).alias("y_hours"),
                ((pl.col("t_cut") - pl.col("t_dep")) / 3600).alias(
                    "elapsed_h"
                ),
            )
        )

    train, test = cuts(train), cuts(test)
    print(
        "trips train",
        train.height,
        "test",
        test.height,
        "classes",
        classes.height,
        flush=True,
    )
    meta = dict(
        n_before_cap=n_before,
        n_train=train.height,
        n_test=test.height,
        regions=test["region"].value_counts().to_dicts(),
        n_classes=classes.height,
        time_edges=TIME_EDGES,
    )
    (OUT / "build_meta.json").write_text(json.dumps(meta, default=str))
    classes.write_parquet(OUT / "classes.parquet")
    places.write_parquet(OUT / "places_raw.parquet")
    gates.write_parquet(OUT / "gates_raw.parquet")
    if not CAPSULE:
        train.write_parquet(WORK / "trips_train.parquet")
    test.write_parquet(WORK / "trips_test.parquet")


def assign_nearest(df, centers, col, max_km):
    """Label each row with the nearest center within max_km, else -1."""
    from sklearn.neighbors import BallTree

    if centers.height == 0:
        return df.with_columns(pl.lit(-1).alias(col))
    C = np.radians(centers.select("lat", "lon").to_numpy())
    X = np.radians(df.select("lat", "lon").to_numpy())
    d, i = BallTree(C, metric="haversine").query(X, k=1)
    ids = centers[col].to_numpy()[i[:, 0]]
    ok = d[:, 0] * 6371.0088 <= max_km
    return df.with_columns(pl.Series(col, np.where(ok, ids, -1)))


def snapshot_pick(test, rng):
    """One (trip, snapshot instant) per ship, the ship at sea at the instant
    (see SNAP_EVERY_H). Adds ``t_cut``; trips never at sea at an instant
    cannot be picked."""
    t0, t1 = epoch(TEST_START), epoch(DATA_END) - MAX_H * 3600
    n = int((t1 - t0) / 3600 / SNAP_EVERY_H)
    inst = np.sort(rng.uniform(t0, t1, n)).round().astype(np.int64)
    dep = test["t_dep"].to_numpy() + int(MIN_ELAPSED_H * 3600)
    arr = test["t_arr"].to_numpy()
    lo = np.searchsorted(inst, dep, side="left")
    hi = np.searchsorted(inst, arr, side="left")
    cnt = np.maximum(hi - lo, 0)
    row = np.repeat(np.arange(test.height), cnt)
    off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    cand = pl.DataFrame({
        "_row": row,
        "t_cut": inst[np.repeat(lo, cnt) + off],
        "imo": test["imo"].to_numpy()[row],
        "_r": rng.random(row.size),
    })
    pick = (cand.with_columns(pl.col("_r").rank("ordinal").over("imo")
                              .alias("_k"))
            .filter(pl.col("_k") == 1).sort("_row"))
    out = test[pick["_row"].to_numpy()].with_columns(
        pl.Series("t_cut", pick["t_cut"].to_numpy()))
    print("snapshots", n, "candidates", row.size, "ships", out.height,
          flush=True)
    return out


def build_class_table(places, gates, keep, stops, train):
    """Destination classes, named from crew-typed destinations at arrival."""
    rows = []
    for r in places.iter_rows(named=True):
        if r["kind"] == "berth" and r["place"] in keep:
            rows.append(
                dict(
                    loc=r["place"],
                    kind="berth",
                    lat=r["lat"],
                    lon=r["lon"],
                    name=None,
                )
            )
    for r in gates.iter_rows(named=True):
        if r["gate"] + 10_000 in keep:
            rows.append(
                dict(
                    loc=r["gate"] + 10_000,
                    kind="gate",
                    lat=r["lat"],
                    lon=r["lon"],
                    name=f"Exit {SECTOR_NAMES[r['gate']]}",
                )
            )
    t = pl.DataFrame(rows)
    n = train.group_by("dst").len().rename({"dst": "loc", "len": "n_train"})
    t = t.join(n, on="loc", how="left").sort(
        ["kind", "n_train"], descending=[False, True]
    )
    t = t.with_row_index("class_id").with_columns(
        pl.col("class_id").cast(pl.Int64)
    )
    return t.select("class_id", "loc", "kind", "name", "lat", "lon", "n_train")


if __name__ == "__main__":
    main()
