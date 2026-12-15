#!/bin/bash
# Download and compact DMA daily files, in parallel; resumable (a day with a
# log in $AIS_DATA/compact/log is skipped by compact_day.py).
# usage: AIS_DATA=<dir> pipeline/run_days.sh START END WORKERS
set -u
cd "$(dirname "$0")"
DATA="${AIS_DATA:-ais_data}"
mkdir -p "$DATA/compact" "$DATA/raw"
python - "$1" "$2" > "$DATA/days.txt" <<'PY'
import sys, datetime as d
a = d.date.fromisoformat(sys.argv[1]); b = d.date.fromisoformat(sys.argv[2])
while a <= b:
    print(a); a += d.timedelta(1)
PY
xargs -P "$3" -I{} sh -c "python compact_day.py {} '$DATA/compact' '$DATA/raw/{}' >> '$DATA/run.log' 2>&1 || echo 'FAIL {}' >> '$DATA/run.log'" < "$DATA/days.txt"
