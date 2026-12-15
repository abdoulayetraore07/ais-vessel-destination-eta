# How to participate

Each section below is a short summary. The
[starting kit](https://github.com/abdoulayetraore07/ais-vessel-destination-eta/blob/main/starting_kit.ipynb) gives
the full argument, with the data analysis behind each choice, and the
[interactive viewer](https://github.com/abdoulayetraore07/ais-vessel-destination-eta/blob/main/viz/viewer.html)
(download the file and open it in a browser) shows the task live.

## The task

Every commercial ship in Danish waters broadcasts its position, speed and
course every few seconds (AIS). We cut 48,196 trips of 6,677 cargo
ships, tankers and passenger ships at a random moment, between 20 % and
80 % of their duration. From the track observed so far, predict jointly:

- **where** the ship will stop next: one of 69 ports, one of
  12 exits of the covered area (the ship leaves the area, going on
  to the North Sea, the Baltic or Norway), or "elsewhere" (a rare place);
- **when**: the hours left, in 13 bins (0-1, 1-2, 2-3, 3-4, 4-6, 6-8, 8-12,
  12-16, 16-24, 24-36, 36-48, 48-72, more than 72 h).

Port authorities, pilots, tug and berth operators plan with the arrival of
ships. The destination and ETA of the AIS message are free text typed by
the crew, and about a quarter of the test trips carry no usable ETA. A forecast with honest uncertainty ("70 % Aarhus
in 4 to 6 h, 20 % it leaves towards the Baltic") is what they can plan
with: a single guess is not.

## The metric

You predict a **probability table** `P[i, k, b]` (sample x destination x
time bin), and are scored by the **mean negative log-likelihood** of what
really happened, lower is better:

    NLL = mean_i  -log max(P[i, k_i, b_i], 1e-6)

It is a strictly proper score: you score best, on average, by reporting the
probabilities you actually believe, neither over- nor under-confident. It
splits exactly into **where** (`-log P(k)`) plus **when** (`-log P(b | k)`),
both shown on the leaderboard. The floor at 1e-6 caps the cost of a single
confident mistake at 13.8, so a handful of trips cannot decide the ranking.
Why not top-1 accuracy plus an ETA error? Because they reward a confident
single guess, which is exactly what is not useful when a ship can still go
two ways (starting kit, section 4).

## The split

- **Training set**: trips that arrived before 1 November 2026 (38,256
  trips).
- **Test sets**: trips that departed from 2 November to 4 December 2026
  (9,940 trips), later than all the training data: you forecast the
  future, as in real use. They are split at random **by ship** into a
  **public** set (live leaderboard) and a **private** set (final ranking).
- **New ships**: 15 % of the ships are absent from the training set
  on purpose. About 28 % of the test trips are by ships your model has
  never seen; the leaderboard reports them apart (`NLL new ships`).
- Dates are removed: you get hours since departure, hour of day and day of
  week. Ships get an anonymous `ship_id`, stable across all sets.

Your code is trained on the platform with **3-fold cross-validation grouped
by ship** on the training set (`NLL (CV)`: always on ships the fold model
never saw). Each fold model predicts the test sets, and the scores are
averaged over the folds.

## What you submit

A single **`submission.py`** defining `class Solver(CompetSolver)`. All
your Python code lives in this one file; you may add non-code files (model
weights, configs) next to it and read them from `meta["submission_dir"]`.

```python
from benchmark_utils.base_solver import CompetSolver


class Solver(CompetSolver):
    name = "submission"

    def get_model(self, meta):
        # meta["classes"]: the K destinations (id, kind, name, lat, lon)
        # meta["places"]: ports and anchorages of the congestion columns
        # meta["time_edges"]: the 13 time bins (hours)
        ...

    def fit(self, model, train):
        # optional, default model.fit(train). `train` is an AISData:
        # train.samples (one row per trip, targets y_port and y_hours),
        # train.points (the observed track), train.congestion
        ...
```

The trained model must expose `predict(data) -> ndarray (n, K, 13)`, rows
in the order of `data.samples`. Start from
`benchmark/solvers/hgb_factorized.py` (the sample submission). The other
baselines (`kNN-wake`, `GRU-joint`) show other routes.

Limits: one hour for the whole run (3 trainings + predictions), 5
submissions a day, no internet access needed or allowed for the data. The
image has Python 3.12, numpy, pandas, scikit-learn, PyTorch and benchopt.

## Run it locally, same code as the server

```bash
pip install -r requirements.txt
benchopt prepare benchmark -d Real                  # copies the data
benchopt run benchmark --config local_config.yml    # Dummy + sample
benchopt run benchmark --config local_config.yml -s my_submission/submission.py
```

The CV and public scores you get locally are the CV and public columns of
the leaderboard: the benchmark you run *is* the benchmark the server runs.
Select your models on the CV score rather than on the public one.

## Baselines

| Model | NLL (CV) | NLL (public) | new ships (public) | top-1 |
|---|---|---|---|---|
| `Dummy` | 5.56 | 5.45 | 5.23 | 16% |
| `kNN-wake` | 3.84 | 3.58 | 3.43 | 49% |
| `GRU-joint` | 3.35 | 3.15 | 2.95 | 57% |
| `HGB-factorized` (sample submission) | 3.12 | 2.92 | 2.82 | 60% |
| `Ensemble` | 3.01 | 2.86 | 2.75 | 60% |

The crew's own Destination and ETA fields, which you do not get, turned
into the same kind of forecast, score 3.66 on the test set
(starting kit, section 6).
