"""Stops, ports and voyages from compacted AIS positions.

Steps
1. ships: Class A vessels with a valid IMO (check digit) and a commercial
   type (cargo, tanker, passenger, or undefined with length >= 60 m).
2. stops: runs of near-zero speed (sog < STOP_SOG) lasting >= STOP_MIN,
   gaps <= STOP_GAP allowed inside a run. Each stop keeps its centroid,
   start/end time and its dominant navigational status.
3. places: stop centroids clustered with DBSCAN (haversine). A place is a
   berth (port) when most of its stops are moored / not at anchor, an
   anchorage otherwise. Places used by too few ships are dropped.
4. voyages: from the end of a berth stop to the start of the next berth stop
   at another port. Anchorage stops in between stay inside the voyage (the
   waiting time is part of the time to arrival).
"""

import numpy as np
import polars as pl

STOP_SOG = 0.5  # knots
STOP_MIN = 45 * 60  # s
STOP_GAP = 30 * 60  # s, max gap inside a stop run
EARTH_KM = 6371.0088

COMMERCIAL = {"Cargo", "Tanker", "Passenger"}


def imo_ok(imo: pl.Expr) -> pl.Expr:
    """IMO check digit: sum of first 6 digits x (7..2), mod 10."""
    s = imo.cast(pl.String)
    d = [s.str.slice(i, 1).cast(pl.Int64, strict=False) for i in range(7)]
    chk = sum(d[i] * (7 - i) for i in range(6)) % 10
    return (imo.is_between(1_000_000, 9_999_999)) & (chk == d[6])


def ship_table(static: pl.DataFrame) -> pl.DataFrame:
    """One row per MMSI: the most frequent valid IMO and static fields."""
    s = static.filter(imo_ok(pl.col("imo")))
    s = s.with_columns(pl.col("ship_type").fill_null("Undefined"))
    agg = (
        s.group_by("mmsi", "imo")
        .agg(pl.col("n").sum().alias("n"))
        .sort("n", descending=True)
        .unique("mmsi", keep="first")
    )

    def mode(c):
        return (
            s.filter(pl.col(c).is_not_null())
            .group_by("mmsi", c)
            .agg(pl.col("n").sum())
            .sort("n", descending=True)
            .unique("mmsi", keep="first")
            .select("mmsi", c)
        )

    out = agg.select("mmsi", "imo")
    for c in ("ship_type", "length", "width", "name"):
        out = out.join(mode(c), on="mmsi", how="left")
    keep = pl.col("ship_type").is_in(list(COMMERCIAL)) | (
        (pl.col("ship_type").is_in(["Undefined", "Other"]))
        & (pl.col("length") >= 60)
    )
    return out.filter(keep)


def find_stops(pos: pl.DataFrame) -> pl.DataFrame:
    """pos sorted by mmsi, ts. Returns one row per stop."""
    p = pos.with_columns(
        (pl.col("sog").fill_null(0.0) < STOP_SOG).alias("still"),
        pl.col("ts").dt.epoch("s").alias("t"),
    )
    p = p.with_columns(
        pl.col("t").diff().over("mmsi").fill_null(10**9).alias("dt"),
        pl.col("still").shift(1).over("mmsi").fill_null(False).alias("prev"),
    )
    # a new run starts when stillness switches on, or after a long gap
    p = p.with_columns(
        ((pl.col("still") != pl.col("prev")) | (pl.col("dt") > STOP_GAP))
        .cum_sum()
        .over("mmsi")
        .alias("run")
    )
    stops = (
        p.filter("still")
        .group_by("mmsi", "run")
        .agg(
            pl.col("t").min().alias("t0"),
            pl.col("t").max().alias("t1"),
            pl.col("lat").median(),
            pl.col("lon").median(),
            (pl.col("nav") == "At anchor").mean().alias("anchor_frac"),
            (pl.col("nav") == "Moored").mean().alias("moored_frac"),
            pl.col("draught").max().alias("draught"),
            pl.len().alias("npts"),
        )
        .filter((pl.col("t1") - pl.col("t0")) >= STOP_MIN)
        .sort("mmsi", "t0")
    )
    return stops.drop("run")


def cluster_places(stops: pl.DataFrame, eps_km=1.5, min_ships=5):
    from sklearn.cluster import DBSCAN

    X = np.radians(stops.select("lat", "lon").to_numpy())
    lab = DBSCAN(
        eps=eps_km / EARTH_KM,
        min_samples=5,
        metric="haversine",
        algorithm="ball_tree",
    ).fit_predict(X)
    st = stops.with_columns(pl.Series("place", lab))
    places = (
        st.filter(pl.col("place") >= 0)
        .group_by("place")
        .agg(
            pl.col("lat").median(),
            pl.col("lon").median(),
            pl.col("mmsi").n_unique().alias("n_ships"),
            pl.len().alias("n_stops"),
            pl.col("anchor_frac").mean(),
            pl.col("moored_frac").mean(),
        )
        .filter(pl.col("n_ships") >= min_ships)
        .with_columns(
            pl.when(pl.col("anchor_frac") > 0.5)
            .then(pl.lit("anchorage"))
            .otherwise(pl.lit("berth"))
            .alias("kind")
        )
    )
    st = st.with_columns(
        pl.when(pl.col("place").is_in(places["place"].implode()))
        .then("place")
        .otherwise(-1)
        .alias("place")
    )
    members = st.filter(pl.col("place") >= 0).select("lat", "lon", "place")
    return st, places.with_columns(pl.lit(eps_km).alias("eps_km")), members


def build_voyages(
    stops: pl.DataFrame, places: pl.DataFrame, min_h=1.0, max_h=7 * 24.0
) -> pl.DataFrame:
    berth = places.filter(pl.col("kind") == "berth")["place"]
    b = stops.filter(pl.col("place").is_in(berth.implode())).sort("mmsi", "t0")
    v = b.with_columns(
        pl.col("place").shift(-1).over("mmsi").alias("dst"),
        pl.col("t0").shift(-1).over("mmsi").alias("t_arr"),
        pl.col("draught").shift(-1).over("mmsi").alias("draught_arr"),
    ).rename({"place": "src", "t1": "t_dep"})
    v = v.filter(
        pl.col("dst").is_not_null() & (pl.col("src") != pl.col("dst"))
    )
    v = v.with_columns(
        ((pl.col("t_arr") - pl.col("t_dep")) / 3600).alias("dur_h")
    )
    return v.filter(pl.col("dur_h").is_between(min_h, max_h)).select(
        "mmsi",
        "src",
        "dst",
        "t_dep",
        "t_arr",
        "dur_h",
        pl.col("draught").alias("draught_dep"),
        "draught_arr",
    )


GAP_EXIT = 2 * 3600  # s: a silence longer than this, while moving, is an exit


def find_exits(pos: pl.DataFrame, min_sog=2.0) -> pl.DataFrame:
    """Track ends (exit) and starts (entry) around long silences while moving.

    Returns rows: mmsi, t, lat, lon, kind in {'exit', 'entry'}.
    """
    p = pos.with_columns(pl.col("ts").dt.epoch("s").alias("t"))
    p = p.with_columns(
        pl.col("t").shift(-1).over("mmsi").alias("t_next"),
        pl.col("t").shift(1).over("mmsi").alias("t_prev"),
    )
    ex = (
        p.filter(
            ((pl.col("t_next") - pl.col("t")) > GAP_EXIT)
            | pl.col("t_next").is_null()
        )
        .filter(pl.col("sog") >= min_sog)
        .select(
            "mmsi",
            "t",
            "lat",
            "lon",
            "sog",
            "cog",
            pl.lit("exit").alias("kind"),
        )
    )
    en = (
        p.filter(
            ((pl.col("t") - pl.col("t_prev")) > GAP_EXIT)
            | pl.col("t_prev").is_null()
        )
        .filter(pl.col("sog") >= min_sog)
        .select(
            "mmsi",
            "t",
            "lat",
            "lon",
            "sog",
            "cog",
            pl.lit("entry").alias("kind"),
        )
    )
    return pl.concat([ex, en]).sort("mmsi", "t")


def cluster_gates(exits: pl.DataFrame, eps_km=12.0, min_ships=20):
    from sklearn.cluster import DBSCAN

    X = np.radians(exits.select("lat", "lon").to_numpy())
    lab = DBSCAN(
        eps=eps_km / EARTH_KM,
        min_samples=10,
        metric="haversine",
        algorithm="ball_tree",
    ).fit_predict(X)
    e = exits.with_columns(pl.Series("gate", lab))
    gates = (
        e.filter(pl.col("gate") >= 0)
        .group_by("gate")
        .agg(
            pl.col("lat").median(),
            pl.col("lon").median(),
            pl.col("mmsi").n_unique().alias("n_ships"),
            pl.len().alias("n"),
            (pl.col("kind") == "exit").mean().alias("exit_frac"),
        )
        .filter(pl.col("n_ships") >= min_ships)
    )
    e = e.with_columns(
        pl.when(pl.col("gate").is_in(gates["gate"].implode()))
        .then("gate")
        .otherwise(-1)
        .alias("gate")
    )
    members = e.filter(pl.col("gate") >= 0).select("lat", "lon", "gate")
    return e, gates.with_columns(pl.lit(eps_km).alias("eps_km")), members


def assign_members(df, members, col, max_km):
    """Label rows with the cluster of the nearest training member point."""
    from sklearn.neighbors import BallTree

    if members.height == 0:
        return df.with_columns(pl.lit(-1).alias(col))
    M = np.radians(members.select("lat", "lon").to_numpy())
    X = np.radians(df.select("lat", "lon").to_numpy())
    d, i = BallTree(M, metric="haversine").query(X, k=1)
    ids = members[col].to_numpy()[i[:, 0]]
    ok = d[:, 0] * EARTH_KM <= max_km
    return df.with_columns(pl.Series(col, np.where(ok, ids, -1)))


def build_trips(stops, places, exits_g, min_h=1.0, max_h=7 * 24.0):
    """Trips between consecutive endpoint events of a ship.

    Endpoint events: berth stops (place id P, kind 'berth'), exits and entries
    at a known gate (id G, offset so ids do not clash with places).
    origin = berth departure (stop end) or gate entry,
    destination = berth arrival (stop start) or gate exit.
    """
    berth = places.filter(pl.col("kind") == "berth")["place"]
    b = stops.filter(pl.col("place").is_in(berth.implode())).select(
        "mmsi",
        pl.col("t0").alias("ts_in"),
        pl.col("t1").alias("ts_out"),
        pl.col("place").cast(pl.Int64).alias("loc"),
        pl.lit("berth").alias("ev"),
        "draught",
    )
    g = exits_g.filter(pl.col("gate") >= 0).select(
        "mmsi",
        pl.col("t").alias("ts_in"),
        pl.col("t").alias("ts_out"),
        (pl.col("gate") + 10_000).cast(pl.Int64).alias("loc"),
        pl.col("kind").alias("ev"),
        pl.lit(None, pl.Float32).alias("draught"),
    )
    ev = pl.concat([b, g]).sort("mmsi", "ts_in")
    nxt = ev.with_columns(
        pl.col("loc").shift(-1).over("mmsi").alias("dst"),
        pl.col("ts_in").shift(-1).over("mmsi").alias("t_arr"),
        pl.col("ev").shift(-1).over("mmsi").alias("ev_dst"),
    )
    trips = (
        nxt.filter(
            pl.col("ev").is_in(["berth", "entry"])
            & pl.col("ev_dst").is_in(["berth", "exit"])
            & (pl.col("loc") != pl.col("dst"))
        )
        .rename({"loc": "src", "ts_out": "t_dep", "ev": "ev_src"})
        .with_columns(
            ((pl.col("t_arr") - pl.col("t_dep")) / 3600).alias("dur_h")
        )
    )
    return trips.filter(pl.col("dur_h").is_between(min_h, max_h)).select(
        "mmsi",
        "src",
        "dst",
        "ev_src",
        "ev_dst",
        "t_dep",
        "t_arr",
        "dur_h",
        pl.col("draught").alias("draught_dep"),
    )


CENTER = (56.0, 11.0)  # rough centre of the Danish straits
GATE_RMIN_KM = 110.0  # exits closer than this are coverage holes
SECTOR_DEG = 30


def gate_of(df: pl.DataFrame) -> pl.DataFrame:
    """Compass sector (0..11) of an exit/entry point, -1 if too central."""
    lat0, lon0 = CENTER
    dy = (pl.col("lat") - lat0) * 111.2
    dx = (pl.col("lon") - lon0) * 111.2 * np.cos(np.radians(lat0))
    r = (dx**2 + dy**2).sqrt()
    ang = pl.arctan2(dy, dx).degrees()  # 0 = east, 90 = north
    sec = (((ang + 360 + SECTOR_DEG / 2) % 360) // SECTOR_DEG).cast(pl.Int64)
    return df.with_columns(
        pl.when(r >= GATE_RMIN_KM).then(sec).otherwise(-1).alias("gate")
    )


SECTOR_NAMES = {
    0: "E",
    1: "ENE",
    2: "NNE",
    3: "N",
    4: "NNW",
    5: "WNW",
    6: "W",
    7: "WSW",
    8: "SSW",
    9: "S",
    10: "SSE",
    11: "ESE",
}


def sector_gates(exits: pl.DataFrame, min_ships=30):
    e = gate_of(exits)
    gates = (
        e.filter(pl.col("gate") >= 0)
        .group_by("gate")
        .agg(
            pl.col("lat").median(),
            pl.col("lon").median(),
            pl.col("mmsi").n_unique().alias("n_ships"),
            pl.len().alias("n"),
        )
        .filter(pl.col("n_ships") >= min_ships)
        .sort("gate")
    )
    return gates
