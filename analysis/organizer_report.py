"""Organizer-side numbers for the starting kit -> organizer_results.json.

    python organizer_report.py WORK SRC DATA_HOME COMPACT RESULTS OUT_JSON

RESULTS: a benchopt results parquet of the baselines on the Real dataset
(all solvers, 3 repetitions), scored here against the private labels with
the scoring program's logic, per solver.
"""

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WORK, SRC, HOME, COMPACT, RESULTS, OUT = map(Path, sys.argv[1:7])
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark"))
from benchmark_utils.metric import NAME, all_scores  # noqa: E402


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
    gap = (kte.t_dep.min() - ktr.t_arr.max()) / 3600
    return {
        "hours between last training arrival and first test departure": round(
            float(gap), 1
        ),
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


def baselines():
    from benchopt.results import read_results

    df = read_results(RESULTS)
    ref = pd.read_parquet(HOME / "reference" / "private.parquet")
    out = {}
    for solver, g in df.groupby("solver_name"):
        rows = []
        for _, r in g.iterrows():
            P = np.asarray(r["objective_private_pred"])
            res = all_scores(ref, P, "private")
            for reg in ("A", "B"):
                m = (ref.region == reg).to_numpy()
                res[f"{NAME}_private_{reg}"] = all_scores(ref[m], P[m], "x")[
                    f"{NAME}_x"
                ]
            rows.append(res)
        sc = pd.DataFrame(rows).mean().to_dict()
        num = g.select_dtypes("number").filter(regex="^objective_").mean()
        sc.update({k.removeprefix("objective_"): v for k, v in num.items()})
        sc["train_time"] = float(g["time"].mean())
        out[solver] = {k: float(v) for k, v in sc.items()}
    return out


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
    )
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:3000])


if __name__ == "__main__":
    main()
