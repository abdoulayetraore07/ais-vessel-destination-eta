# Port Oracle: where will this ship be in 24 hours?

A [Codabench](https://www.codabench.org) challenge powered by
[benchopt](https://benchopt.github.io), built from the DataCamp
[template](https://github.com/x-datascience-datacamp/template_codabench).

A commercial ship is at sea in Danish waters. From the AIS track it has
sailed so far and the destination and ETA its crew typed, forecast **where
it will be 1, 2, 4, 8, 16 and 24 hours later**, as **25 possible
trajectories** (scenarios). Ships follow lanes and split at forks: the
scenarios say which way, how likely, and how fast. Score: the **energy
score** of the scenarios against the true positions (a strictly proper
score for a joint forecast), each horizon scaled by the typical distance
travelled. A probability table of the next port and arrival time is an
optional second output, scored apart.

<p align="center"><img src="starting_kit_assets/demo.gif" width="720"
alt="A ship at sea, the 25 trajectories forecast by the model, and where it really went"></p>

- **Data**: six months (June to December 2026) of AIS messages of the
  [Danish Maritime Authority](http://aisdata.ais.dk/), 3.9 billion
  messages turned into 41,522 samples of 6,661 ships, with the destination
  and ETA their crews typed. *Contains data
  from the Danish Maritime Authority, used in accordance with the conditions
  for the use of Danish public data.*
- **Split**: trained on June-October, tested on November-December (the
  future), with 15 % of the ships never seen in training (a third of the
  test samples). The test sets are calendar snapshots (the ships at sea at
  random instants), one sample per ship; public and private split by ship.
  The official ranking is a time capsule: the frozen submissions re-run on
  ships at sea after the close, since past positions are public and can be
  looked up.
- **The question**: a lane forecast a port, a pilot or a coastguard can
  plan with. Read the motion (the first hours), guess the destination (the
  day), and fuse the track with what the crew typed.
- **Baselines** (private set, score / km): `B0-static` (the ship stays)
  2.31 / 279 km, `B1-dead-reckoning` (straight line) 2.13 / 363,
  `B2-hgb-point` (gradient boosting, one point) 0.684 / 96,
  `B3-knn-wake` (tracks of past ships that sailed here) 0.622 / 92,
  `B4-port-then-track` (destination model, then real tracks to it)
  0.650 / 80, `B5-sea-lane` (the sample submission: destination model,
  tracks matched on the motion, aligned on the ship, stratified scenarios)
  0.556 / 71.
- **Design experiments**: five rounds of measured reviews: the projection
  (UTM 32N, 0.31 % worst distance error), the horizon weighting fixed by a
  rule written before any ranking, radio gaps in the labels, the end-of-window
  bias found and removed, the separation of strong models (z = 18), Monte
  Carlo noise, drift month by month; earlier leaks found and fixed
  (chaining a ship's trips, the horizon given away by the cut rule, a clock
  in the inputs) and the look-up attack measured. All in
  [`analysis/experiments/`](analysis/experiments/) and
  [`docs/red_team.md`](docs/red_team.md).
- **Viewer**: [`viz/viewer.html`](viz/viewer.html), replay 40 ships and
  their 25 scenarios hour by hour (one self-contained file, open it in a
  browser).

Start with the **[starting kit](starting_kit.ipynb)**.

Team members: read the **[team guide (French)](docs/GUIDE_EQUIPE.md)**
first: the design choices, scores, how to run and what is left to do.

<!-- BEGIN DataCamp course section. Delete up to END for a general release. -->
## DataCamp course: instructions and grading

Your challenge is graded on the three points of
[What the starting kit must show](#what-the-starting-kit-must-show): the data
is interesting, the question is interesting and this data can answer it, and
the evaluation can answer the question. Only what the starting kit shows
counts.

To hand in:

- [ ] Everything in [Before opening the competition](#before-opening-the-competition)
      is checked.
- [ ] The starting kit is executed and committed with its outputs.
- [ ] The repository link and the Codabench competition link are sent to the
      instructors.

### What the starting kit must show

A good challenge makes three points, each backed by evidence in the starting
kit notebook and tied to its exploratory data analysis (EDA).

| Point | Evidence expected in the starting kit |
|---|---|
| **The data is interesting.** | Where it comes from, its license, its size in independent units (patients, sites, sessions, not rows). It is not an already-solved toy dataset. |
| **The question is interesting and this data can answer it.** | Who would use the model and for what decision. A simple baseline clearly beats the `Dummy` floor, and leaves room above it. |
| **The evaluation can answer the question.** | Why this metric and not the obvious alternative. Why this split, which unit it holds out and why it matches deployment. Checks that it does not leak. Public and private scores of the baseline agree, and the test set is big enough for leaderboard gaps to mean something. |

The starting kit carries the full argument. The Participate page is a short
summary of it that links to the notebook. Keep both easy to read: short code
cells, every figure with a title, axis labels and a one-line takeaway, and the
notebook committed **with its outputs** so it reads on GitHub without running
it.
<!-- END DataCamp course section. -->

## Repository layout

| Path | Content |
|---|---|
| `starting_kit.ipynb` (`starting_kit.py`) | the starting kit, executed with its outputs (jupytext pair) |
| `starting_kit_assets/` | GIF, coastline, organizer-side numbers the kit shows (`organizer_results.json`) |
| `benchmark/objective.py` | the task: forward-chaining CV (3 folds) then a fit on the whole training set, scores on CV and public |
| `benchmark/benchmark_utils/metric.py` | the metric (energy score, variogram score, coverage; NLL of the optional table), shared with scoring |
| `benchmark/benchmark_utils/data.py` | `AISData`, the data format, and feature helpers |
| `benchmark/benchmark_utils/tracks.py`, `port_model.py`, `port_track.py` | track library, destination model, port-then-track model shared by the baselines |
| `benchmark/benchmark_utils/base_solver.py` | the submission contract (`CompetSolver`) |
| `benchmark/datasets/real.py` | `prepare()` downloads the data (participants) or builds the splits (organizers) |
| `benchmark/datasets/simulated.py` | synthetic ships with a learnable signal, for smoke tests and CI |
| `benchmark/solvers/` | `B0-static` ... `B5-sea-lane` (`sea_lane.py`, the sample submission) |
| `ingestion_program/`, `scoring_program/` | the Codabench programs |
| `competition.yaml`, `pages/` | the competition and its pages |
| `pipeline/` | organizer pipeline: raw DMA files to trips, features and labels |
| `analysis/` | organizer analyses: crew reference, numbers of the starting kit, design experiments |
| `viz/` | demo generator, interactive viewer, GIF |
| `tools/` | bundle, CI data, data release, time capsule, Docker |
| `docs/` | red-team audit, time capsule procedure |

## Running locally

```bash
pip install -r requirements.txt
benchopt prepare benchmark -d Real                    # downloads the data
benchopt run benchmark --config local_config.yml      # the 6 baselines
benchopt run benchmark -d Simulated                   # smoke test, no data
benchopt test benchmark --skip-install                # design checks
```

The platform runs the phase config, `phases/main/input_data/config.yaml`
(dataset, seed 42, 4 repetitions = 3 CV folds + the fit on the whole
training set, whose predictions alone are scored on the test sets): keep `local_config.yml` in
sync.

## Organizer pipeline (rebuilding the data from scratch)

Needs about 40 GB of free disk and 3-4 hours for six months (one day of
raw data is a 600 MB zip, 3 GB of CSV, processed out of core with DuckDB).

```bash
pip install duckdb polars scikit-learn pyarrow pyproj
pipeline/run_days.sh 2026-06-01 2026-12-11 3        # download + compact, resumable
python pipeline/build_events.py  WORK               # stops, exits, ships
python pipeline/build_dataset.py WORK OUT           # ports, gates, trips, splits
python pipeline/features.py      WORK OUT           # files for participants
python analysis/crew_reference.py OUT DATA_HOME     # human reference
AIS_SOURCE=OUT benchopt prepare benchmark -d Real --force
python tools/make_data_release.py                   # participant zip
```

Every random choice is seeded (`SEED = 2026`, salted hashes for ids and
splits), so the pipeline rebuilds the same data.

## Building and testing the bundle

```bash
# the bundle ships the prepared data
benchopt prepare benchmark --config local_config.yml
python tools/create_bundle.py   # -> bundle.zip, to upload on Codabench
```

The bundle carries the competition config, the pages, the programs, the
sample submission and the phase data, from `$BENCHOPT_DATA_HOME` (default
`benchmark/data`):

- `input_data`: the config, the benchmark and the prepared data, without the
  private labels. Submissions run with it.
- `reference_data`: the private labels (the `reference/` folder written by
  `prepare`). Only the scoring program reads it, with the metric of
  `benchmark_utils`, which the bundle copies next to it.

A benchmark or data change is a new upload of the phase, not an image
rebuild. It runs on Codabench's default compute workers, so you need no
server of your own. Keep the prepared data small (tens of MB), in a compact
format (Parquet, `.npz`) rather than raw files.

To run the platform path locally, extract the bundle and run its programs:

```bash
python -c "import zipfile; zipfile.ZipFile('bundle.zip').extractall('_codabench/bundle')"
python _codabench/bundle/ingestion_program/ingestion.py \
    --submission-dir _codabench/bundle/solution \
    --input-data _codabench/bundle/main_phase/input_data \
    --output-dir _codabench/ingestion
python _codabench/bundle/scoring_program/scoring.py \
    --prediction-dir _codabench/ingestion \
    --reference-dir _codabench/bundle/main_phase/reference_data \
    --output-dir _codabench/scoring
cat _codabench/scoring/scores.json
```

`python tools/run_docker.py` does the same inside the Docker image (needs
`pip install docker`).

## CI

`.github/workflows/test.yml` lints, runs `benchopt test`, smoke-runs the
six baselines on `Simulated`, writes synthetic data in the layout of the
prepared `Real` dataset (`tools/make_ci_data.py`, private labels included)
and runs the bundle's ingestion and scoring end to end on it, and builds
the Docker image.

## Credits

Data: Danish Maritime Authority (AIS). Coastline: Natural Earth (public
domain). Projection: pyproj / PROJ (EPSG:25832). Template and platform: DataCamp team, benchopt, Codabench.
