# Port Oracle: probabilistic destination and arrival of ships

A [Codabench](https://www.codabench.org) challenge powered by
[benchopt](https://benchopt.github.io), built from the DataCamp
[template](https://github.com/x-datascience-datacamp/template_codabench).

A commercial ship is caught in the middle of a trip in Danish waters. From
the AIS track it has sailed so far and the destination and ETA its crew
typed, predict **where** it will stop next
(one of 69 ports, one of 12 exits of the covered area, or
elsewhere) and **when** (13 bins of hours left), as one joint probability
table. Score: the negative log-likelihood of what really happened, split
into a *where* and a *when* part.

<p align="center"><img src="starting_kit_assets/demo.gif" width="720"
alt="A ship in mid-trip and the model's bets on its next stop"></p>

- **Data**: six months (June to December 2026) of AIS messages of the
  [Danish Maritime Authority](http://aisdata.ais.dk/), 3.9 billion
  messages turned into 41,467 trips of 6,638 ships, with the destination
  and ETA their crews typed. *Contains data
  from the Danish Maritime Authority, used in accordance with the conditions
  for the use of Danish public data.*
- **Split**: trained on June-October, tested on November-December (the
  future), with 15 % of the ships never seen in training. The test sets
  are calendar snapshots (the ships at sea at random instants), one sample
  per ship; public and private split by ship. The official ranking is a
  time capsule: the frozen submissions re-run on trips sailed after the
  close, since past trips are public and can be looked up.
- **The question**: fuse the track with what the crew typed. When should a
  model believe the humans, and when overrule them?
- **Baselines**: `Dummy` (prior), `Crew-only` (believe the crew),
  `kNN-wake` (past ships that sailed here), `GRU-joint` (a recurrent
  network on the track), `HGB-factorized` (the sample submission: gradient
  boosting on track + crew, calibrated), `Ensemble` (a weighted pool).
  Public NLL: 5.43, 4.01, 3.48, 3.29, 2.66, 2.64. Secondary scores: when
  is the crew wrong (`brier_crew`), and the expected arrivals per port of
  each snapshot (`port_mse`).
- **Design experiments**: three leaks found and fixed (chaining a ship's
  trips, the horizon given away by the cut rule, a clock in the inputs),
  the look-up attack measured, three inputs tested and rejected (traffic
  around the ship, forecast weather, age of the crew's edits), all in
  [`analysis/experiments/`](analysis/experiments/) and
  [`docs/red_team.md`](docs/red_team.md).
- **Viewer**: [`viz/viewer.html`](viz/viewer.html), replay 40 trips and the
  model's bets live (one self-contained file, open it in a browser).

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
| `benchmark/objective.py` | the task: 3 folds grouped by ship, scores on CV, public, regions |
| `benchmark/benchmark_utils/metric.py` | the metric (joint NLL, where / when split), shared with scoring |
| `benchmark/benchmark_utils/data.py` | `AISData`, the data format, and feature helpers |
| `benchmark/benchmark_utils/base_solver.py` | the submission contract (`CompetSolver`) |
| `benchmark/datasets/real.py` | `prepare()` downloads the data (participants) or builds the splits (organizers) |
| `benchmark/datasets/simulated.py` | synthetic ships with a learnable signal, for smoke tests and CI |
| `benchmark/solvers/` | `Dummy`, `kNN-wake`, `HGB-factorized` (sample submission), `GRU-joint`, `Ensemble` |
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
benchopt run benchmark --config local_config.yml      # Dummy + sample, 3 folds
benchopt run benchmark -d Simulated                   # smoke test, no data
benchopt test benchmark --skip-install                # design checks
```

The platform runs the phase config, `phases/main/input_data/config.yaml`
(dataset, seed 42, 3 repetitions = 3 folds): keep `local_config.yml` in
sync.

## Organizer pipeline (rebuilding the data from scratch)

Needs about 40 GB of free disk and 3-4 hours for six months (one day of
raw data is a 600 MB zip, 3 GB of CSV, processed out of core with DuckDB).

```bash
pip install duckdb polars scikit-learn pyarrow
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
four baselines on `Simulated`, writes synthetic data in the layout of the
prepared `Real` dataset (`tools/make_ci_data.py`, private labels included)
and runs the bundle's ingestion and scoring end to end on it, and builds
the Docker image.

## Credits

Data: Danish Maritime Authority (AIS). Coastline: Natural Earth (public
domain). Template and platform: DataCamp team, benchopt, Codabench.
