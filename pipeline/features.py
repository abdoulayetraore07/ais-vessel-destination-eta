"""Stage 3: from trips with a cut time to the files participants receive.

Inputs (WORK): trips_train.parquet, trips_test.parquet, pos_comm/b*.parquet,
stops_all.parquet, ships.parquet; (OUT): classes.parquet.
Outputs (OUT): {train,test}/samples.parquet, {train,test}/points.parquet,
private/labels.parquet,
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
    pts = pl.concat(out).sort("sample_id", "dt_h")
    x, y = to_km(pts["lat"].to_numpy(), pts["lon"].to_numpy())
    return pts.with_columns(pl.Series("x_km", x, pl.Float32),
                            pl.Series("y_km", y, pl.Float32))


# Sea-Lane targets: the position at min(t_cut + h, t_arr) for these
# horizons (hours): after the arrival (berth stop or exit of the covered
# area) the position stays at the arrival point. Linear interpolation
# between the two reports around the target time; a label framed by a
# reception gap longer than LABEL_MAX_GAP_S is flagged (``pos_ok_*`` False)
# and left out of the score (measured on the v3 test: 2.9 % of the labels,
# the ranking of the baselines is the same with or without them).
HORIZONS_H = (1, 2, 4, 8, 16, 24)
LABEL_MAX_GAP_S = 2 * 3600
# Planar coordinates in km: UTM zone 32N (EPSG:25832) minus a fixed offset.
# Distances within 0.31 % of the WGS84 geodesic over the whole area
# (0.21 % at Bornholm); the plain lat/lon scaling used before was off by
# 1.1 % (median) to 9.6 %.
UTM_EPSG, X0_KM, Y0_KM = 25832, 500.0, 6200.0


def to_km(lat, lon):
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:4326", f"EPSG:{UTM_EPSG}",
                              always_xy=True)
    e, n = tr.transform(np.asarray(lon, float), np.asarray(lat, float))
    return e / 1000 - X0_KM, n / 1000 - Y0_KM


def targets_for(samples):
    """Per sample, the position at each horizon (x/y km) and its flag."""
    hs = list(HORIZONS_H)
    q = pl.concat([
        samples.select("sample_id", "mmsi", "t_cut", "t_arr").with_columns(
            pl.lit(h).alias("h"),
            pl.min_horizontal(pl.col("t_cut") + h * 3600,
                              pl.col("t_arr")).alias("tq"))
        for h in hs])
    out = []
    for b in range(NB):
        qq = q.filter((pl.col("mmsi") % NB) == b).sort("mmsi", "tq")
        if qq.height == 0:
            continue
        pos = (pl.read_parquet(WORK / "pos_comm" / f"b{b}.parquet",
                               columns=["mmsi", "ts", "lat", "lon"])
               .with_columns(pl.col("ts").dt.epoch("s").alias("t"))
               .select("mmsi", "t", "lat", "lon").sort("mmsi", "t"))
        bw = qq.join_asof(pos.rename({"t": "tb", "lat": "la0", "lon": "lo0"}),
                          left_on="tq", right_on="tb", by="mmsi",
                          strategy="backward")
        fw = qq.join_asof(pos.rename({"t": "tf", "lat": "la1", "lon": "lo1"}),
                          left_on="tq", right_on="tf", by="mmsi",
                          strategy="forward")
        out.append(bw.join(fw.select("sample_id", "h", "tf", "la1", "lo1"),
                           on=["sample_id", "h"]))
    j = pl.concat(out).with_columns(
        pl.col("tf").fill_null(pl.col("tb")),
        pl.col("la1").fill_null(pl.col("la0")),
        pl.col("lo1").fill_null(pl.col("lo0")))
    a = (pl.when(pl.col("tf") == pl.col("tb")).then(0.0)
         .otherwise((pl.col("tq") - pl.col("tb"))
                    / (pl.col("tf") - pl.col("tb"))))
    j = j.with_columns(a.alias("a")).with_columns(
        (pl.col("la0") + pl.col("a") * (pl.col("la1") - pl.col("la0")))
        .alias("lat"),
        (pl.col("lo0") + pl.col("a") * (pl.col("lo1") - pl.col("lo0")))
        .alias("lon"),
        ((pl.col("tf") - pl.col("tb")) <= LABEL_MAX_GAP_S).alias("ok"))
    x, y = to_km(j["lat"].to_numpy(), j["lon"].to_numpy())
    j = j.with_columns(pl.Series("x", x, pl.Float32),
                       pl.Series("y", y, pl.Float32))
    wide = j.pivot(on="h", index="sample_id", values=["x", "y", "ok"])
    ren = {}
    for h in hs:
        for c, pre in (("x", "pos_x"), ("y", "pos_y"), ("ok", "pos_ok")):
            ren[f"{c}_{h}"] = f"{pre}_{h}h"
    wide = wide.rename(ren)
    order = [f"{pre}_{h}h" for pre in ("pos_x", "pos_y", "pos_ok")
             for h in hs]
    return wide.select("sample_id", *order)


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
        tg = targets_for(s)
        s = s.join(tg, on="sample_id", how="inner")
        pos_cols = tg.columns[1:]
        lab_cols = ["sample_id", "y_port", "y_hours", *pos_cols]
        if split == "train":
            # cv_day: day of the cut since the start of the training period,
            # for the forward-chaining CV (training samples only)
            s = s.with_columns(
                ((pl.col("t_cut") - pl.col("t_cut").min()) // 86400)
                .cast(pl.Int32).alias("cv_day"))
            cols = public_cols + ["cv_day", "y_port", "y_hours", *pos_cols]
            s.select(cols).write_parquet(
                OUT / split / "samples.parquet"
            )
        else:
            s.select(public_cols).write_parquet(
                OUT / split / "samples.parquet"
            )
            (OUT / "private").mkdir(exist_ok=True)
            # snap: the calendar snapshot of the sample (organizer only:
            # it groups the test ships seen at the same instant)
            s.select(
                *lab_cols, "region",
                pl.col("t_cut").rank("dense").cast(pl.Int32).alias("snap"),
            ).write_parquet(
                OUT / "private" / "labels.parquet"
            )
        pts.write_parquet(OUT / split / "points.parquet", compression="zstd")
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
        # planar coordinates of the destinations and places, for the
        # participants (same km frame as the points and the targets)
        for f in ("classes.parquet", "places_raw.parquet"):
            t = pl.read_parquet(OUT / f).drop("x_km", "y_km", strict=False)
            x, y = to_km(t["lat"].fill_null(np.nan).to_numpy(),
                         t["lon"].fill_null(np.nan).to_numpy())
            t.with_columns(pl.Series("x_km", x, pl.Float32),
                           pl.Series("y_km", y, pl.Float32)).write_parquet(
                OUT / f)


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
