# How to participate

Each section below is a short summary. The
[starting kit](https://github.com/abdoulayetraore07/ais-vessel-destination-eta/blob/main/starting_kit.ipynb) gives
the full argument, with the data analysis behind each choice, and the
[interactive viewer](https://github.com/abdoulayetraore07/ais-vessel-destination-eta/blob/main/viz/viewer.html)
(download the file and open it in a browser) replays 40 ships and their 25 scenarios hour by hour.

## The task

Every commercial ship in Danish waters broadcasts its position, speed and
course every few seconds (AIS), and a destination and an ETA typed by its
crew. We stopped the clock at random instants in November and December
2026 (**calendar snapshots** of the sea) and took, for each ship at sea on
a trip, the track it has sailed so far and what its crew says. Forecast
**where it will be 1, 2, 4, 8, 16 and 24 hours later**, as **25
scenarios**: 25 possible trajectories, each a sequence of 6 positions in
km.

Why scenarios? A ship at the mouth of the Great Belt goes north or south;
a tanker may be at its berth in 6 hours, or still at anchor. One point in
the middle is a position no ship will ever be at. The scenarios say which
lanes, how likely (how many of the 25 take each one) and how fast. Ports,
pilots, tugs and the coastguard plan with exactly this: who will be where,
and with what certainty. The crew's destination and ETA help, but they are
free text typed by hand: codes, typos, routes ("SKAW>GDANSK"), stale values
or nothing at all. **The challenge is to read the motion for the first
hours, guess the destination for the day, and fuse the track with the
crew.**

Once a ship has arrived (stopped at a berth, or left the area through one
of its 12 exits), it stays at its arrival point: 69 % of the test ships
have arrived within 24 h.

## The metric

You predict `X[i, m, h, :]`, scenario `m` of sample `i` at horizon `h`, in
km. The score is the **energy score**, lower is better:

    ES_i = mean_m |X_m - y| - 1/(2 M^2) sum_{m,m'} |X_m - X_m'|

where `|.|` is the Euclidean norm over the 12 coordinates (6 horizons x 2)
and `y` the true trajectory. Each horizon is divided by the typical
distance travelled at that horizon (21, 38, 68, 116, 172, 199 km, measured
on the training set), so that no horizon dominates; this rule was fixed
before any model was ranked. The leaderboard averages `ES_i` over the
samples.

It is a strictly proper score for a joint forecast: you score best, on
average, by drawing the scenarios from the distribution you actually
believe. A single point repeated 25 times is scored like a point error and
loses to an honest cloud; scenarios that move independently at each
horizon are scored worse than coherent trajectories. Why not the error of
the best scenario (minADE), as in trajectory forecasting? Because it
rewards spreading scenarios everywhere (starting kit, section 4).

Labels that fall in a radio gap of more than 2 hours (3 %) are left out of
the score. Shown, not ranked: the energy score in km, the short (1-4 h) and
long (8-24 h) horizons apart, the variogram score (how well the scenarios
link the horizons), the coverage of the central 80 % of the scenarios, the
score on ships never seen in training, and the NLL of the optional table.

**Optional: the next port and the arrival time.** Your model may also
expose `predict_proba(data) -> (n, 82, 13)`: a probability table over the
next stop (69 ports, 12 exits, "elsewhere") and the hours left (13 bins).
It is scored by its negative log-likelihood (`nll_public`) and shown on the
leaderboard; without it, the uniform table is scored. It does not rank.

## The split

- **Training set**: trips that arrived before 1 November 2026 (38,242
  samples of 5,590 ships), each cut once, uniformly over the trip, with the
  6 future positions and the next stop and arrival time.
- **Test sets**: calendar snapshots from 2 November to 4 December 2026
  (198 instants, 3,280 samples, **one per ship**), later than all the
  training data: you forecast the future, as in real use. One sample per
  ship, because a ship's next position would tell where its previous trip
  ended. Split at random **by ship** into a **public** set (live
  leaderboard, 1,670) and a **private** set (1,610).
- **New ships**: 15 % of the ships are absent from the training set on
  purpose: a third of the test samples are by ships your model has never
  seen; the leaderboard reports them apart.
- Dates are removed: you get hours since departure, hour of day and day of
  week. Ships get an anonymous `ship_id`, stable across all sets.

Your code is trained on the platform with **forward-chaining
cross-validation**: 3 folds, each validating on a later block of days,
training on what had arrived before, with ships held out (`ES (CV)`). Then
it is trained once on the whole training set, and that model alone predicts
the test sets.

**Final ranking: the time capsule.** The test weeks are public AIS data,
so a past position can be looked up (we measured it: the last point of a
test sample identifies the ship in almost every case). The live
leaderboard is therefore a practice ranking. After the close, the
organizers re-run the frozen submissions on ships at sea **after** the
competition closed, with the same ports, classes and pipeline; that ranking
is the official one (`docs/time_capsule.md`).

## What you submit

A single **`submission.py`** defining `class Solver(CompetSolver)`. All
your Python code lives in this one file; you may add non-code files (model
weights, configs) next to it and read them from `meta["submission_dir"]`.

```python
from benchmark_utils.base_solver import CompetSolver


class Solver(CompetSolver):
    name = "submission"

    def get_model(self, meta):
        # meta["classes"]: the 82 destinations (id, kind, name, lat, lon,
        #                  x_km, y_km)
        # meta["places"]: ports and anchorages found in the data
        # meta["time_edges"]: the 13 time bins (hours)
        ...

    def fit(self, model, train):
        # optional, default model.fit(train). `train` is an AISData:
        # train.samples (one row per sample, targets pos_x_{h}h,
        # pos_y_{h}h, pos_ok_{h}h, y_port, y_hours), train.points (the
        # observed track)
        ...
```

The trained model must expose `predict(data) -> ndarray (n, 25, 6, 2)`, in
km, rows in the order of `data.samples`, and may expose
`predict_proba(data) -> ndarray (n, 82, 13)`. Start from
`benchmark/solvers/sea_lane.py` (the sample submission). The other
baselines show other routes.

Limits: one hour for the whole run (4 trainings + predictions), 5
submissions a day, no internet access needed or allowed for the data. The
image has Python 3.12, numpy, pandas, scikit-learn, PyTorch and benchopt.

## Run it locally, same code as the server

```bash
pip install -r requirements.txt
benchopt prepare benchmark -d Real                  # copies the data
benchopt run benchmark --config local_config.yml    # the 6 baselines
benchopt run benchmark --config local_config.yml -s my_submission/submission.py
```

The CV and public scores you get locally are the CV and public columns of
the leaderboard: the benchmark you run *is* the benchmark the server runs.
Select your models on the CV score rather than on the public one.

## Baselines

| Model | ES (CV) | ES (public) | ES (private) | km (private) | new ships (private) | 80 % coverage |
|---|---|---|---|---|---|---|
| `B0-static` (the ship stays) | 2.335 | 2.277 | 2.308 | 279 | 2.259 | - |
| `B1-dead-reckoning` (straight line) | 2.010 | 2.131 | 2.125 | 363 | 2.185 | - |
| `B2-hgb-point` (one point per horizon) | 0.759 | 0.710 | 0.684 | 96 | 0.709 | - |
| `B3-knn-wake` (tracks of past ships here) | 0.692 | 0.634 | 0.622 | 92 | 0.610 | 0.85 |
| `B4-port-then-track` (destination, then real tracks) | 0.728 | 0.670 | 0.650 | 80 | 0.665 | 0.87 |
| `B5-sea-lane` (sample submission) | 0.644 | 0.566 | 0.556 | 71 | 0.568 | 0.90 |

Not moving at all beats a straight line in km: ships turn, slow down and
berth. A point forecast pays for having no spread. The kNN reads the motion
best (the best model from 1 to 4 h), B4 knows the destination (better than
the kNN at 16 and 24 h): the sample submission does both (the best from
8 h), 0.104 better than B4 on the public set, 18 standard errors apart. Its scenarios are a little too wide (90 % of the
truths in its central 80 %): there is room for a sharper and better
model, which the energy score rewards.
