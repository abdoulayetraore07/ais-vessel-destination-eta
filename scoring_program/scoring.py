"""Scoring program for the competition.

The ingestion run cross-validates the submission, one fold per repetition.
Each row of ``results.parquet`` holds the fold's metrics (``objective_*``)
and its predictions on each test set (``objective_<test set>_pred``).

- ``cv``, ``train_time``: averaged over the folds.
- Each test set with labels in the phase ``reference_data``
  (``<test set>.parquet``: ``y_port``, ``y_hours``, ``region``, A for ships
  seen in training and B for new ships) is scored ONCE, on the predictions
  of the run trained on the whole training set (``full_fit``, the last
  repetition). Without that run, on the average of the fold models'
  predictions. The forward-chaining folds train on 2/5 to 4/5 of the
  period, too little to score the test sets.
  ``nll_private`` is the ranking score; its ``where`` / ``when`` parts,
  top-1 accuracy and per-region scores come with it.

The metric is the benchmark's ``benchmark_utils/metric.py``, which
``tools/create_bundle.py`` copies next to this program.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark_utils.metric import NAME, all_scores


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
    rows = df[full] if full.any() else df
    # Scores from the reference labels replace the per-fold averages.
    for ref in sorted(reference_dir.glob("*.parquet")):
        y_true = pd.read_parquet(ref)
        folds = [np.stack(p) if p.dtype == object else np.asarray(p)
                 for p in rows[f"objective_{ref.stem}_pred"]]
        P = np.mean(folds, axis=0)
        res = all_scores(y_true, P, ref.stem)
        for region in ("A", "B"):
            m = (y_true["region"] == region).to_numpy()
            if m.any():
                res[f"{NAME}_{ref.stem}_{region}"] = all_scores(
                    y_true[m], P[m], "x")[f"{NAME}_x"]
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
