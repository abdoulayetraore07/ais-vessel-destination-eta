"""Scoring program for the competition.

The ingestion run cross-validates the submission, one fold per repetition,
then trains it once on the whole training set (``full_fit``). Each row of
``results.parquet`` holds the run's metrics (``objective_*``) and its
scenarios on each test set (``objective_<test set>_pred``, and the optional
port x time table, ``objective_<test set>_proba``).

- ``*_cv``, ``train_time``: averaged over the cross-validation folds.
- Each test set with labels in the phase ``reference_data``
  (``<test set>.parquet``: the positions ``pos_*``, ``y_port``,
  ``y_hours``, ``region``: A for ships seen in training, B for new ships)
  is scored ONCE, on the scenarios of the whole-training-set run (without
  it, on those of the last fold, the one trained on the most data:
  scenarios cannot be averaged across models). ``es_private`` is the
  ranking score; the km, short / long, per-horizon, variogram, coverage
  and per-region scores come with it.
- A submission without the optional table is scored on that task as the
  uniform table (every cell 1 / (82 x 13)): ``nll`` = log(1066) = 6.97.

The metrics are the benchmark's ``benchmark_utils/metric.py``, which
``tools/create_bundle.py`` copies next to this program.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark_utils.metric import (NAME, N_BINS, port_scores,
                                    track_scores)


def _missing(v):
    return v is None or (np.isscalar(v) and pd.isna(v))


def _array(v):
    """A stored prediction back to an ndarray (parquet nests the arrays)."""
    a = np.asarray(v)
    while a.dtype == object:
        a = np.stack([_array(x) for x in a])
    return a.astype(np.float64)


def main(prediction_dir, reference_dir, output_dir):
    from benchopt.results import read_results

    df = read_results(prediction_dir / "results.parquet")

    scores = {}
    metrics = df.select_dtypes("number").filter(regex="^objective_")
    full = metrics.pop("objective_full_fit").to_numpy() == 1 if (
        "objective_full_fit" in metrics) else np.zeros(len(df), bool)
    folds_only = metrics[~full] if (~full).any() else metrics
    for col, value in folds_only.mean().items():
        scores[col.removeprefix("objective_")] = value
    rows = df[full] if full.any() else df.iloc[[-1]]
    row = rows.iloc[-1]
    # Scores from the reference labels replace the per-fold averages.
    for ref in sorted(reference_dir.glob("*.parquet")):
        y_true = pd.read_parquet(ref)
        X = _array(row[f"objective_{ref.stem}_pred"])
        res = track_scores(y_true, X, ref.stem)
        key = f"objective_{ref.stem}_proba"
        if key in row and not _missing(row[key]):
            P = _array(row[key])
        else:
            K = int(y_true.attrs.get("n_classes", 82))
            P = np.full((len(y_true), K, N_BINS), 1.0)
        res.update(port_scores(y_true, P, ref.stem))
        for region in ("A", "B"):
            m = (y_true["region"] == region).to_numpy()
            if m.any():
                res[f"{NAME}_{ref.stem}_{region}"] = track_scores(
                    y_true[m].reset_index(drop=True), X[m], "x")[f"{NAME}_x"]
        scores.update(res)
    if not scores or np.isnan(list(scores.values())).any():
        raise SystemExit(f"[scoring] missing or NaN scores: {list(scores)}")

    # benchopt times the solver's run (training), ingestion the whole run.
    scores["train_time"] = df["time"].mean()  # all runs, full one too
    scores["duration"] = json.loads(
        (prediction_dir / "metadata.json").read_text())["duration"]

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "scores.json").write_text(
        json.dumps({k: float(v) for k, v in scores.items()}))
    # Keys only: the log is shown to the submitter, values include hidden
    # private metrics.
    print(f"[scoring] wrote {', '.join(scores)} to scores.json")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Competition scoring")
    parser.add_argument("--prediction-dir", default="/app/input/res")
    parser.add_argument("--reference-dir", default="/app/input/ref")
    parser.add_argument("--output-dir", default="/app/output")
    args = parser.parse_args()

    main(Path(args.prediction_dir), Path(args.reference_dir),
         Path(args.output_dir))
