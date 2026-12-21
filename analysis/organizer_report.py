"""Organizer-side numbers for the starting kit -> organizer_results.json.

    python organizer_report.py WORK SRC DATA_HOME COMPACT RESULTS OUT_JSON

RESULTS: a benchopt results parquet of the baselines on the Real dataset
(all solvers, 3 CV folds + the whole-training-set run), scored here against
the private labels with the scoring program's logic, per solver. Also
gathers the round-5 checks of the Sea-Lane design (``experiments/r5_*.json``).
"""

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WORK, SRC, HOME, COMPACT, RESULTS, OUT = map(Path, sys.argv[1:7])
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark"))
from benchmark_utils.metric import (NAME, N_BINS, port_scores,  # noqa: E402
                                    track_scores)


def data_stats():
    logs = [
        json.loads(Path(f).read_text())
        for f in sorted(glob.glob(str(COMPACT / "log" / "*.json")))
    ]
    days = sorted(lg["day"] for lg in logs)
    return dict(
        n_days=len(days),
        first_day=days[0],
        last_day=days[-1],
        n_raw_reports=int(sum(lg["n_raw"] for lg in logs)),
        raw_zip_gb=sum(lg["zip_mb"] for lg in logs) / 1024,
        n_class_a_in_box=int(sum(lg["n_class_a_in_box"] for lg in logs)),
    )


def leakage():
    ktr = pd.read_parquet(WORK / "keys_train.parquet")
    kte = pd.read_parquet(WORK / "keys_test.parquet")
    gap = (kte.t_cut.min() - ktr.t_arr.max()) / 3600
    both = kte.merge(ktr, on="imo", suffixes=("", "_tr"))
    overlap = int(((both.t_dep < both.t_arr_tr)
                   & (both.t_arr > both.t_dep_tr)).sum())
    return {
        "hours between last training arrival and first test cut": round(
            float(gap), 1
        ),
        "test trips overlapping a training trip of the same ship": overlap,
        "trips shared by train and test": int(
            len(set(zip(ktr.imo, ktr.t_dep)) & set(zip(kte.imo, kte.t_dep)))
        ),
        "max time of an input point after the cut (h)": float(
            max(
                pd.read_parquet(HOME / "real" / k / "points.parquet")[
                    "dt_h"
                ].max()
                for k in ("train", "public", "private")
            )
        ),
        "test trips by ships absent from training (%)": round(
            100 * float((kte.region == "B").mean()), 1
        ),
        "ships in training": int(ktr.imo.nunique()),
        "max test trips per ship (chaining check)": int(
            kte.groupby("imo").size().max()
        ),
        "calendar snapshots in the test sets": int(
            kte.t_cut.nunique()
        ),
    }


def _array(v):
    a = np.asarray(v)
    while a.dtype == object:
        a = np.stack([_array(x) for x in a])
    return a.astype(np.float64)


def baselines():
    from benchopt.results import read_results

    df = read_results(RESULTS)
    ref = pd.read_parquet(HOME / "reference" / "private.parquet")
    out = {}
    for solver, g in df.groupby("solver_name"):
        full = g["objective_full_fit"] == 1
        row = g[full].iloc[-1]
        X = _array(row["objective_private_pred"])
        sc = track_scores(ref, X, "private")
        key = "objective_private_proba"
        if key in row and isinstance(row[key], (list, np.ndarray)):
            P = _array(row[key])
        else:
            P = np.ones((len(ref), 82, N_BINS))
        sc.update(port_scores(ref, P, "private"))
        for reg in ("A", "B"):
            m = (ref.region == reg).to_numpy()
            sc[f"{NAME}_private_{reg}"] = track_scores(
                ref[m].reset_index(drop=True), X[m], "x")[f"{NAME}_x"]
        cv = g[~full].select_dtypes("number").filter(regex="_cv$").mean()
        pub = g[full].select_dtypes("number").filter(regex="_public").iloc[-1]
        sc.update({k.removeprefix("objective_"): v for k, v in cv.items()})
        sc.update({k.removeprefix("objective_"): v for k, v in pub.items()})
        sc["train_time"] = float(g["time"].mean())
        sc["has_table"] = float(isinstance(row.get(key), (list, np.ndarray)))
        out[solver] = {k: float(v) for k, v in sc.items()}
    return out


def checks():
    d = Path(__file__).resolve().parent / "experiments"
    return {f.stem: json.loads(f.read_text())
            for f in sorted(d.glob("r5_*.json"))}


def main():
    bm = json.loads((SRC / "build_meta.json").read_text())
    res = dict(
        data=data_stats(),
        dataset=dict(
            n_trips_before_cap=int(sum(bm["n_before_cap"])),
            n_trips_after_cap=int(bm["n_train"] + bm["n_test"]),
        ),
        leakage=leakage(),
        crew_reference=json.loads(
            (SRC / "crew_reference_scores.json").read_text()
        ),
        baselines=baselines(),
        audit=json.loads((Path(__file__).resolve().parent / "experiments"
                          / "audit_v3.json").read_text()),
        checks=checks(),
    )
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:3000])


if __name__ == "__main__":
    main()
