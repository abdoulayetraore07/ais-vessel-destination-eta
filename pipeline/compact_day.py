"""Compact one DMA daily AIS archive (aisdk-YYYY-MM-DD.zip) into Parquet.

Usage: python compact_day.py YYYY-MM-DD OUT_DIR RAW_DIR [--keep]

Writes, in OUT_DIR:
  pos/DAY.parquet     Class A reports inside the study box, one row per
                      (MMSI, 2-minute bin): ts, lat, lon, sog, cog, heading,
                      nav status, draught
  static/DAY.parquet  every distinct (MMSI, IMO, type, size, draught,
                      destination, ETA) combination seen that day, with its
                      first/last time: static data, and the crew-typed
                      destination/ETA kept apart for the human reference
  log/DAY.json        counts and timings
The raw zip and CSV are deleted afterwards unless --keep.
"""

import json
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import duckdb

BIN_S = 120
BOX = dict(lat0=53.0, lat1=59.5, lon0=2.0, lon1=17.5)


def main(day, out_dir, raw_dir, keep=False):
    t0 = time.time()
    out, raw = Path(out_dir), Path(raw_dir)
    for sub in ("pos", "static", "log"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    if (out / "log" / f"{day}.json").exists():
        return
    raw.mkdir(parents=True, exist_ok=True)
    zpath = raw / f"aisdk-{day}.zip"
    if not zpath.exists():
        tmp = raw / f"aisdk-{day}.part"
        urllib.request.urlretrieve(
            f"http://aisdata.ais.dk/aisdk-{day}.zip", tmp
        )
        tmp.rename(zpath)
    t1 = time.time()
    with zipfile.ZipFile(zpath) as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        z.extract(name, raw)
    csv = raw / name
    t2 = time.time()

    con = duckdb.connect()
    con.execute(
        "SET memory_limit='4GB'; SET threads=2; "
        f"SET temp_directory='{raw}/duck_tmp'"
    )
    con.execute(f"""
        CREATE TEMP VIEW src AS
        SELECT * FROM read_csv('{csv}', header=true, all_varchar=true,
                               normalize_names=true, ignore_errors=true)
    """)
    cols = [r[0] for r in con.execute("DESCRIBE src").fetchall()]

    def c(*names):
        for n in names:
            for cand in (n, "_" + n):
                if cand in cols:
                    return cand
        raise KeyError((names, cols))

    ts, mob = c("timestamp", "_timestamp"), c("type_of_mobile")
    nav = c("navigational_status")
    sizes = [c(f"size_{k}", k) for k in "abcd"]
    con.execute(f"""
        CREATE TEMP TABLE a AS
        SELECT
          COALESCE(TRY_STRPTIME({ts}, '%d/%m/%Y %H:%M:%S'),
                   TRY_STRPTIME({ts}, '%Y-%m-%d %H:%M:%S')) AS ts,
          TRY_CAST({c("mmsi")} AS BIGINT) AS mmsi,
          TRY_CAST({c("latitude")} AS DOUBLE) AS lat,
          TRY_CAST({c("longitude")} AS DOUBLE) AS lon,
          TRY_CAST({c("sog")} AS FLOAT) AS sog,
          TRY_CAST({c("cog")} AS FLOAT) AS cog,
          TRY_CAST({c("heading")} AS FLOAT) AS heading,
          {nav} AS nav,
          TRY_CAST({c("draught")} AS FLOAT) AS draught,
          TRY_CAST({c("imo")} AS BIGINT) AS imo,
          {c("name")} AS name, {c("callsign")} AS callsign,
          {c("ship_type")} AS ship_type, {c("cargo_type")} AS cargo_type,
          TRY_CAST({c("width")} AS FLOAT) AS width,
          TRY_CAST({c("length")} AS FLOAT) AS length,
          {', '.join(f'TRY_CAST({s} AS FLOAT) AS size_{k}' for s, k in zip(sizes, 'abcd'))},
          {c("destination")} AS destination, {c("eta")} AS eta
        FROM src
        WHERE {mob} = 'Class A'
    """)
    n_raw = con.execute("SELECT count(*) FROM src").fetchone()[0]
    con.execute(f"""
        CREATE TEMP TABLE box AS SELECT * FROM a
        WHERE ts IS NOT NULL AND mmsi IS NOT NULL
          AND lat BETWEEN {BOX['lat0']} AND {BOX['lat1']}
          AND lon BETWEEN {BOX['lon0']} AND {BOX['lon1']}
    """)
    n_a = con.execute("SELECT count(*) FROM box").fetchone()[0]
    pos_path = out / "pos" / f"{day}.parquet"
    con.execute(f"""
        COPY (
          SELECT mmsi,
                 min(ts) AS ts,
                 arg_min(lat, ts) AS lat, arg_min(lon, ts) AS lon,
                 median(sog) AS sog, arg_min(cog, ts) AS cog,
                 arg_min(heading, ts) AS heading, arg_min(nav, ts) AS nav,
                 max(draught) AS draught
          FROM box
          WHERE sog IS NULL OR sog <= 40
          GROUP BY mmsi, epoch(ts)::BIGINT // {BIN_S}
          ORDER BY mmsi, ts
        ) TO '{pos_path}' (FORMAT parquet, COMPRESSION zstd)
    """)
    st_path = out / "static" / f"{day}.parquet"
    con.execute(f"""
        COPY (
          SELECT mmsi, imo, ship_type, width, length, draught, destination, eta,
                 min(ts) AS first_ts, max(ts) AS last_ts, count(*) AS n,
                 any_value(name) AS name, any_value(callsign) AS callsign,
                 any_value(cargo_type) AS cargo_type,
                 any_value(size_a) AS size_a, any_value(size_b) AS size_b,
                 any_value(size_c) AS size_c, any_value(size_d) AS size_d
          FROM box
          GROUP BY ALL
          ORDER BY mmsi, first_ts
        ) TO '{st_path}' (FORMAT parquet, COMPRESSION zstd)
    """)
    n_pos = con.execute(
        f"SELECT count(*), count(DISTINCT mmsi) FROM '{pos_path}'"
    ).fetchone()
    con.close()
    zbytes = zpath.stat().st_size
    csv.unlink()
    if not keep:
        zpath.unlink()
    log = dict(
        day=day,
        n_raw=n_raw,
        n_class_a_in_box=n_a,
        n_pos=n_pos[0],
        n_mmsi=n_pos[1],
        zip_mb=round(zbytes / 1e6, 1),
        pos_mb=round(pos_path.stat().st_size / 1e6, 2),
        static_mb=round(st_path.stat().st_size / 1e6, 2),
        download_s=round(t1 - t0, 1),
        unzip_s=round(t2 - t1, 1),
        process_s=round(time.time() - t2, 1),
    )
    (out / "log" / f"{day}.json").write_text(json.dumps(log))
    print(json.dumps(log), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], keep="--keep" in a)
