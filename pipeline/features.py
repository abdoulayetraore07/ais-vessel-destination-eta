"""Stage 3: from trips with a cut time to the files participants receive.

Inputs (WORK): trips_train.parquet, trips_test.parquet, pos_comm/b*.parquet,
stops_all.parquet, ships.parquet; (OUT): classes.parquet.
Outputs (OUT): {train,test}/samples.parquet, {train,test}/points.parquet,
{train,test}/congestion.parquet, private/labels.parquet,
reference/crew.parquet.
"""

import hashlib
import sys
from pathlib import Path

import numpy as np
import polars as pl

import os  # noqa: E402

DATA_ROOT = Path(os.environ.get("AIS_DATA", "ais_data"))  # organizer data root
WORK = Path(sys.argv[1] if len(sys.argv) > 1 else str(DATA_ROOT / "work"))
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else str(DATA_ROOT / "challenge"))
COMPACT = Path(str(DATA_ROOT / "compact"))
NB = 32  # ship buckets (memory bound: ~6M rows each over 6 months)
# Organizer secret: with it, anyone could recompute the anonymous ids from
# public IMO numbers. Never commit it.
SALT = os.environ["AIS_SALT"]
RECENT_H, RECENT_STEP = 6, 10 * 60  # last 6 h every 10 min
OLD_STEP, MAX_POINTS = 30 * 60, 96  # before: every 30 min, cap
MAX_GAP = 30 * 60  # a target time with no report within
from voyages import STOP_MIN as _SM  # noqa: E402

STOP_MIN_S = int(_SM)  # seconds
NAV_CODES = {
    "Under way using engine": 1,
    "At anchor": 2,
    "Moored": 3,
    "Restricted maneuverability": 4,
    "Constrained by her draught": 5,
    "Not under command": 6,
    "Under way sailing": 7,
    "Aground": 8,
}


def hid(prefix, x):
    return hashlib.sha256(f"{SALT}{prefix}{x}".encode()).hexdigest()[:10]


def target_times(df):
    """Per sample, the resampling grid ending at t_cut (newest last)."""
    rows = []
    for sid, t0, tc in df.select("sample_id", "t_dep", "t_cut").iter_rows():
        recent = np.arange(tc, max(t0, tc - RECENT_H * 3600) - 1, -RECENT_STEP)
        start_old = recent[-1] - OLD_STEP
        old = (
            np.arange(start_old, t0 - 1, -OLD_STEP)
            if start_old >= t0
            else np.array([], int)
        )
        t = np.concatenate([recent, old])[:MAX_POINTS][::-1]
        rows.append((np.full(t.size, sid, dtype=object), t))
    sid = np.concatenate([r[0] for r in rows])
    t = np.concatenate([r[1] for r in rows])
    return pl.DataFrame(
        {"sample_id": sid.astype(str), "t": t.astype(np.int64)}
    )


def points_for(samples):
    out = []
    for b in range(NB):
        s = samples.filter((pl.col("mmsi") % NB) == b)
        if s.height == 0:
            continue
        pos = (
            pl.read_parquet(WORK / "pos_comm" / f"b{b}.parquet")
            .with_columns(pl.col("ts").dt.epoch("s").alias("t"))
            .select("mmsi", "t", "lat", "lon", "sog", "cog", "heading", "nav")
            .sort("mmsi", "t")
        )
        tt = target_times(s).join(
            s.select("sample_id", "mmsi", "t_cut"), on="sample_id"
        )
        tt = tt.sort("mmsi", "t")
        j = tt.join_asof(
            pos.rename({"t": "t_obs"}),
            left_on="t",
            right_on="t_obs",
            by="mmsi",
            strategy="backward",
        )
        j = j.filter((pl.col("t") - pl.col("t_obs")) <= MAX_GAP)
        out.append(
            j.select(
                "sample_id",
                ((pl.col("t") - pl.col("t_cut")) / 3600)
                .cast(pl.Float32)
                .alias("dt_h"),
                pl.col("lat").cast(pl.Float32),
                pl.col("lon").cast(pl.Float32),
                pl.col("sog").cast(pl.Float32),
                pl.col("cog").cast(pl.Float32),
                pl.col("heading").cast(pl.Float32),
                pl.col("nav")
                .replace_strict(NAV_CODES, default=0)
                .cast(pl.Int8)
                .alias("nav"),
            )
        )
    return pl.concat(out).sort("sample_id", "dt_h")


def congestion(samples, classes):
    """Ships of any kind stopped at each berth / anchorage at the cut time."""
    stops = pl.read_parquet(WORK / "stops_all.parquet")
    places = pl.read_parquet(OUT / "places_raw.parquet")
    from voyages import assign_members

    pmem = pl.read_parquet(OUT / "place_members.parquet")
    stops = assign_members(stops, pmem, "place", 1.5).filter(
        pl.col("place") >= 0
    )
    tc = samples["t_cut"].to_numpy()
    cols = {"sample_id": samples["sample_id"]}
    for r in places.sort("place").iter_rows(named=True):
        s = stops.filter(pl.col("place") == r["place"])
        # a stop is known at tc only once it has lasted STOP_MIN: count the
        # ships stopped for at least that long and still there at tc (no
        # look-ahead: whether a short stop will last is not known yet)
        t0 = np.sort(s["t0"].to_numpy() + STOP_MIN_S)
        t1 = np.sort(s["t1"].to_numpy())
        n = np.maximum(
            np.searchsorted(t0, tc, side="right")
            - np.searchsorted(t1, tc, side="left"),
            0,
        )
        cols[f"place_{r['place']}"] = n.astype(np.int16)
    return pl.DataFrame(cols)


def crew_reference(samples):
    st = (
        pl.scan_parquet(str(COMPACT / "static" / "*.parquet"))
        .select("mmsi", "destination", "eta", "first_ts")
        .collect()
        .with_columns(pl.col("first_ts").dt.epoch("s").alias("t"))
        .filter(pl.col("destination").is_not_null())
        .sort("mmsi", "t")
    )
    s = samples.select("sample_id", "mmsi", "t_cut").sort("mmsi", "t_cut")
    j = s.join_asof(
        st, left_on="t_cut", right_on="t", by="mmsi", strategy="backward"
    )
    return j.select("sample_id", "destination", "eta", "t_cut")


def crew_inputs(crew):
    """What the crew broadcast, as last known at the cut, given to the
    participants: the free-text destination (digits removed, so that no date
    typed in it can date the trip) and the crew ETA as hours from the cut
    (never the date itself)."""
    eta = pl.col("eta").str.strptime(
        pl.Datetime("us", "UTC"), "%d/%m/%Y %H:%M:%S", strict=False
    )
    h = (eta.dt.epoch("s") - pl.col("t_cut")) / 3600
    return crew.select(
        "sample_id",
        pl.col("destination")
        .str.replace_all(r"[0-9]", "")
        .str.strip_chars()
        .alias("crew_dest"),
        pl.when(h.is_between(-240, 720)).then(h).otherwise(None)
        .cast(pl.Float32)
        .alias("crew_eta_h"),
    )


def make_samples(trips, ships, split):
    s = trips.join(
        ships.select("mmsi", "ship_type", "length", "width"), on="mmsi"
    ).with_columns(
        pl.struct("imo", "t_dep")
        .map_elements(
            lambda r: hid("s", f"{r['imo']}-{r['t_dep']}"),
            return_dtype=pl.String,
        )
        .alias("sample_id"),
        pl.col("imo")
        .map_elements(lambda i: hid("ship", i), return_dtype=pl.String)
        .alias("ship_id"),
        pl.from_epoch("t_cut", time_unit="s").alias("cut_dt"),
    )
    s = s.with_columns(
        pl.col("cut_dt").dt.hour().alias("hour"),
        pl.col("cut_dt").dt.weekday().alias("weekday"),
    )
    return s


def main():
    classes = pl.read_parquet(OUT / "classes.parquet")
    ships = pl.read_parquet(WORK / "ships.parquet")
    for split in ("train", "test"):
        if not (WORK / f"trips_{split}.parquet").exists():
            continue  # time capsule: test only
        trips = pl.read_parquet(WORK / f"trips_{split}.parquet")
        s = make_samples(trips, ships, split)
        (OUT / split).mkdir(parents=True, exist_ok=True)
        pts = points_for(s)
        npts = pts.group_by("sample_id").len().rename({"len": "n_points"})
        s = s.join(npts, on="sample_id", how="inner")
        cong = congestion(s, classes)
        crew = crew_reference(s)
        s = s.join(crew_inputs(crew), on="sample_id", how="left")
        public_cols = [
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
        lab_cols = ["sample_id", "y_port", "y_hours"]
        if split == "train":
            s.select(public_cols + ["y_port", "y_hours"]).write_parquet(
                OUT / split / "samples.parquet"
            )
        else:
            s.select(public_cols).write_parquet(
                OUT / split / "samples.parquet"
            )
            (OUT / "private").mkdir(exist_ok=True)
            s.select(lab_cols + ["region"]).write_parquet(
                OUT / "private" / "labels.parquet"
            )
        pts.write_parquet(OUT / split / "points.parquet", compression="zstd")
        cong.write_parquet(
            OUT / split / "congestion.parquet", compression="zstd"
        )
        (OUT / "reference").mkdir(exist_ok=True)
        crew.write_parquet(
            OUT / "reference" / f"crew_{split}.parquet"
        )
        # organizer-only table with true ids/times, for analysis and the viewer
        s.select(
            "sample_id",
            "mmsi",
            "imo",
            "src",
            "dst",
            "t_dep",
            "t_arr",
            "t_cut",
            "y_port",
            "y_hours",
            *(["region"] if split == "test" else []),
        ).write_parquet(WORK / f"keys_{split}.parquet")
        print(split, s.height, pts.height, flush=True)
    if not os.environ.get("AIS_CAPSULE"):
        name_classes(classes)


def norm_dest(e):
    return (
        e.str.to_uppercase()
        .str.replace_all(r"[^A-Z ]", " ")
        .str.replace_all(r"\s+", " ")
        .str.strip_chars()
    )


JUNK = (
    r"UNKNOWN|^NONE$|^N A$|^NA$|ORDERS|^TBA$|^TBN$|FISHING|^SEA$|"
    r"SOLBOLAGET|BOLAGET|^AT SEA$|^PILOT"
)


def name_classes(classes):
    """Name each port class after the destination most often typed by the
    crews of the training trips that ended there (organizer-side: the crew
    strings themselves are not given to participants)."""
    crew = pl.read_parquet(OUT / "reference" / "crew_train.parquet")
    lab = pl.read_parquet(OUT / "train" / "samples.parquet").select(
        "sample_id", "y_port"
    )
    d = (
        crew.join(lab, on="sample_id")
        .with_columns(norm_dest(pl.col("destination")).alias("dest"))
        .filter(pl.col("dest").str.len_chars() >= 3)
        .filter(~pl.col("dest").str.contains(JUNK))
    )
    top = (
        d.group_by("y_port", "dest")
        .len()
        .sort("len", descending=True)
        .group_by("y_port", maintain_order=True)
        .agg(
            pl.col("dest").first().alias("top"),
            (pl.col("len").first() / pl.col("len").sum()).alias("top_share"),
        )
    )
    classes = classes.drop("top", "top_share", strict=False).join(
        top, left_on="class_id", right_on="y_port", how="left"
    )
    classes = classes.with_columns(
        pl.when(pl.col("kind") == "berth")
        .then(
            pl.concat_str(
                [
                    pl.lit("Port "),
                    pl.col("class_id").cast(pl.String),
                    pl.lit(" ("),
                    pl.col("top").fill_null("unnamed"),
                    pl.lit(")"),
                ]
            )
        )
        .otherwise(pl.col("name"))
        .alias("name")
    )
    classes.write_parquet(OUT / "classes.parquet")
    print(classes.select("class_id", "kind", "name", "top_share", "n_train"))


if __name__ == "__main__":
    main()
