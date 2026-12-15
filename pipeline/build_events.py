"""Stage 1: ships, stops, track exits/entries over the whole period.

Processes the compacted positions in ship buckets (mmsi % N) to bound memory.
Writes to WORK:
  ships.parquet         commercial ships (valid IMO) with static fields
  stops_all.parquet     stops of every Class A vessel (for congestion)
  exits.parquet         exits / entries of commercial ships
  pos_comm/b*.parquet   positions of commercial ships, per bucket
"""

import glob
import sys
from pathlib import Path

import polars as pl

from voyages import find_exits, find_stops, ship_table

import os  # noqa: E402

DATA_ROOT = Path(os.environ.get("AIS_DATA", "ais_data"))  # organizer data root
COMPACT = Path(
    sys.argv[1] if len(sys.argv) > 1 else str(DATA_ROOT / "compact")
)
WORK = Path(sys.argv[2] if len(sys.argv) > 2 else str(DATA_ROOT / "work"))
NB = 32  # ship buckets (memory bound: ~6M rows each over 6 months)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "pos_comm").mkdir(exist_ok=True)
    done = sorted(
        Path(f).stem for f in glob.glob(str(COMPACT / "log" / "*.json"))
    )
    static = pl.concat(
        [pl.read_parquet(COMPACT / "static" / f"{d}.parquet") for d in done]
    )
    ships = ship_table(static)
    ships.write_parquet(WORK / "ships.parquet")
    print("ships", ships.height, flush=True)
    comm = set(ships["mmsi"].to_list())
    files = [str(COMPACT / "pos" / f"{d}.parquet") for d in done]
    stops_all, exits = [], []
    for b in range(NB):
        pos = (
            pl.scan_parquet(files)
            .filter((pl.col("mmsi") % NB) == b)
            .collect()
            .sort("mmsi", "ts")
        )
        s = find_stops(pos)
        stops_all.append(s)
        pc = pos.filter(pl.col("mmsi").is_in(list(comm)))
        exits.append(find_exits(pc))
        pc.write_parquet(WORK / "pos_comm" / f"b{b}.parquet")
        print("bucket", b, pos.height, pc.height, s.height, flush=True)
        del pos, pc
    pl.concat(stops_all).write_parquet(WORK / "stops_all.parquet")
    pl.concat(exits).write_parquet(WORK / "exits.parquet")


if __name__ == "__main__":
    main()
