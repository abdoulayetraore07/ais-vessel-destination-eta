# %% [markdown]
# # Port Oracle: where will this ship be in 24 hours?
#
# **Starting kit of the Codabench challenge** (DataCamp, M2 Data Science, IP Paris).
#
# A commercial ship is sailing through Danish waters. From the track it has
# sailed so far, and from what its crew typed in its AIS message (a
# destination and an ETA, often right, sometimes stale, sometimes silent),
# give **25 scenarios of where it will be 1, 2, 4, 8, 16 and 24 hours
# later**. A ship at a fork can go two ways; a ship in a strait can slow
# down for a pilot or berth in two hours: a single line is the wrong answer,
# a calibrated **cloud of real-looking trajectories** is the right one.
#
# ![25 scenarios per ship, as the hours pass](starting_kit_assets/demo.gif)
#
# *Above: the strongest baseline (B5) on ships it never saw. Thin lines: its
# 25 scenarios; white: the track so far; green: where the ship really went.
# The [interactive viewer](viz/viewer.html) replays 40 ships.*
#
# The notebook answers the three questions a good challenge must answer:
#
# 1. **Is the data interesting?** (section 1)
# 2. **Is the question interesting, and can this data answer it?** (sections 2-3, 6)
# 3. **Can the evaluation answer the question?** (sections 4-5, 7)
#
# Every flaw we found in our own design is shown with its measure and its
# fix ("flaw / parade"). Section 8 shows how to submit. Every figure ends
# with its takeaway, computed, in bold.

# %%
import json
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "benchmark"))
sys.path.insert(0, str(ROOT / "benchmark" / "solvers"))
from benchmark_utils.data import load_meta, load_split  # noqa: E402
from benchmark_utils.metric import (HORIZONS_H, M_SCENARIOS, SCALE_KM,  # noqa: E402
                                    central_coverage, energy_score, positions,
                                    track_scores, variogram_score)

DATA = Path(os.environ.get("BENCHOPT_DATA_HOME", ROOT / "benchmark" / "data")) / "real"
ASSETS = ROOT / "starting_kit_assets"
ORG = json.loads((ASSETS / "organizer_results.json").read_text())
CHK = ORG["checks"]

# Plot style: one categorical order, recessive axes, text in text inks.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, MUTE, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": MUTE,
    "ytick.color": MUTE, "axes.titleweight": "bold", "axes.titlesize": 11,
    "axes.titlelocation": "left", "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "font.size": 9.5})

train = load_split(DATA / "train")
public = load_split(DATA / "public")
private = load_split(DATA / "private")
meta = load_meta(DATA / "meta")
classes = meta["classes"]
Ytr, oktr = positions(train.samples)
Ypub, okpub = positions(public.samples)
print(f"train {len(train)} ships x trips, public {len(public)}, private {len(private)}; "
      f"scenarios {M_SCENARIOS} x horizons {list(HORIZONS_H)} h x (x, y) km")

# %% [markdown]
# ## 1. The data
#
# **Source.** The Danish Maritime Authority (DMA) publishes every AIS
# message received by its coastal stations: [aisdata.ais.dk](http://aisdata.ais.dk/),
# one file per day, about 17 million messages and 3 GB of CSV a day
# (*contains data from the Danish Maritime Authority*).
#
# **From messages to ships at sea.** The organizer pipeline (`pipeline/`)
# reads six months of it, keeps the reports of large ships (class A),
# detects their stops, clusters them into ports, finds the exits of the
# covered area, and cuts trips; it then records where each ship really was
# at each horizon after the cut. What you get is far from the raw stream,
# and far from a toy:

# %%
d = ORG["data"]
units = pd.DataFrame({
    "set": ["train", "public test", "private test"],
    "samples": [len(train), len(public), len(private)],
    "ships": [train.samples.ship_id.nunique(), public.samples.ship_id.nunique(),
              private.samples.ship_id.nunique()],
})
print(f"Raw data: {d['n_days']} days, {d['first_day']} to {d['last_day']}, "
      f"{d['n_raw_reports'] / 1e9:.2f} billion AIS messages, "
      f"{d['raw_zip_gb']:.0f} GB of zip files.")
print(f"After the pipeline: {ORG['dataset']['n_trips_before_cap']} trips, "
      f"{ORG['dataset']['n_trips_after_cap']} after capping ferries (2 trips per ship "
      "and week) and keeping one calendar snapshot per ship in the test sets.")
units

# %% [markdown]
# Positions are given in a **planar frame in km** (`x_km`, `y_km`: UTM zone
# 32N, shifted), so that a distance is a distance. Flaw / parade: our first
# frame (longitude scaled by cos 56 deg) was off by up to 9.6 % against the
# true geodesic distance; UTM 32N stays within 0.31 % over the whole area:

# %%
pj = CHK["r5_proj"]
print(pd.DataFrame({k: {"plain lat/lon scaling, median %": v["local_rel_err_pct"]["50"],
                        "plain, worst %": v["local_rel_err_pct"]["100"],
                        "UTM 32N, worst %": v["utm32_rel_err_pct"]["100"]}
                    for k, v in pj.items() if k != "data_extent"}).T)
print("Takeaway: the score is in kilometres, so the frame had to be right: UTM 32N "
      f"keeps every distance within {max(v['utm32_rel_err_pct']['100'] for k, v in pj.items() if k != 'data_extent'):.2f} % "
      "of the geodesic, Bornholm included.")

# %%
import matplotlib.patches as mpatches  # noqa: E402
from matplotlib.collections import PatchCollection  # noqa: E402

land = json.loads((ASSETS / "land_km.geojson").read_text())["geometry"]


def draw_land(ax, xlim=(-420, 480), ylim=(-340, 420)):
    patches = [mpatches.Polygon(np.array(p[0])) for p in land["coordinates"]]
    ax.add_collection(PatchCollection(patches, fc="#eef0f2", ec="#b8c2cc", lw=0.4))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


fig, ax = plt.subplots(figsize=(9, 6.2))
draw_land(ax)
pts = train.points.sample(min(len(train.points), 300_000), random_state=0)
ax.scatter(pts.x_km, pts.y_km, s=0.15, color=BLUE, alpha=0.08, rasterized=True,
           label="observed tracks (sample of points)")
ports = classes[classes.kind == "berth"]
gates = classes[classes.kind == "gate"]
size = 10 + 200 * ports.n_train / ports.n_train.max()
ax.scatter(ports.x_km, ports.y_km, s=size, color=ORANGE, edgecolor="white", lw=0.8,
           zorder=3, label="ports (size: training trips)")
ax.scatter(gates.x_km, gates.y_km, s=60, marker="D", color=VIOLET, edgecolor="white",
           lw=0.8, zorder=3, label="exits of the area")
for r in ports.nlargest(8, "n_train").itertuples():
    ax.annotate(r.name.split("(")[-1].rstrip(")"), (r.x_km, r.y_km), xytext=(5, 3),
                textcoords="offset points", fontsize=8, color=INK)
ax.plot([-380, -280], [-310, -310], color=INK, lw=2)
ax.text(-330, -300, "100 km", ha="center", fontsize=8, color=INK)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=8, frameon=False)
ax.set_title(f"Training tracks, {len(ports)} ports and {len(gates)} exits")
plt.show()
print("Takeaway: traffic is dense and structured along a few corridors (the Great Belt, "
      "the Sound, the Skagerrak): there are lanes to learn, and forks where they split.")

# %%
s = train.samples
X0tr = train.last_point()[["x_km", "y_km"]].to_numpy()
dist = np.linalg.norm(Ytr - X0tr[:, None], axis=2)
fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.2))
vc = s.ship_type.value_counts()
axs[0].barh(vc.index[::-1], vc.values[::-1], color=BLUE)
axs[0].set_title("Samples by ship type")
axs[0].set_xlabel("training samples")
axs[1].boxplot([dist[:, j] for j in range(6)], showfliers=False,
               medianprops=dict(color=ORANGE, lw=2))
axs[1].set_xticks(range(1, 7), [f"+{h} h" for h in HORIZONS_H])
axs[1].set_ylabel("km from the cut position")
axs[1].set_title("How far ships go")
arrived = (s.y_hours.to_numpy()[:, None] <= HORIZONS_H[None]).mean(0)
axs[2].bar([f"+{h}" for h in HORIZONS_H], arrived, color=VIOLET)
axs[2].set_ylim(0, 1)
axs[2].set_ylabel("share already arrived")
axs[2].set_title("Arrived (berth or exit) by horizon")
plt.tight_layout()
plt.show()
print(f"Takeaway: in 24 h a ship moves {np.median(dist[:, 5]):.0f} km (median), up to "
      f"{np.percentile(dist[:, 5], 95):.0f} km (95th pct); {arrived[5]:.0%} of the training samples "
      "have berthed or left the area by then and stay at their arrival point: the horizon spans "
      "'still at sea' and 'already there'.")

# %% [markdown]
# ## 2. The question: who needs this forecast?
#
# Vessel traffic services, pilots and tugs plan with where ships will be;
# search and rescue needs who is near a position in 4 hours; port and
# terminal planners need who arrives today. Every ship broadcasts a
# *Destination* and an *ETA* typed by its crew (you get both, as last
# broadcast before the cut: `crew_dest`, `crew_eta_h`), but they are free
# text: codes ("DKAAR"), names, routes ("SKAW>GDANSK"), or nothing useful
# ("FOR ORDERS"). The track never lies about where the ship is, but a ship
# in the Kattegat can still go two ways.
#
# So the question is: **where will this ship be, with honest uncertainty**,
# using both what it does and what its crew says. The useful answer is a
# **distribution of trajectories**: a cloud that splits at a fork, that
# stays tight in a channel, and whose points are places ships really go.

# %%
from benchmark_utils.baselines import CrewEncoder  # noqa: E402

K = len(classes)
enc = CrewEncoder(K)
Pc, n_seen = enc.fit_transform(s)  # out of fold: P(next stop | typed string)
right = Pc.argmax(1) == s.y_port.to_numpy()
frac_tr = s.elapsed_h / (s.elapsed_h + s.y_hours)
eta_ok = np.isfinite(s.crew_eta_h) & (s.crew_eta_h > 0)
eta_err = np.log(s.crew_eta_h[eta_ok] / s.y_hours[eta_ok])
fig, axs = plt.subplots(1, 2, figsize=(11, 3.3))
g = pd.DataFrame({"b": pd.cut(frac_tr, np.linspace(0, 1, 5)), "right": right,
                  "known": n_seen > 0}).groupby("b", observed=True).mean()
mid = [b.mid for b in g.index]
axs[0].plot(mid, g.right, "o-", color=BLUE, lw=2, label="the string points to the true stop")
axs[0].plot(mid, g.known, "o-", color=MUTE, lw=2, label="string seen in other ships' trips")
axs[0].set_ylim(0, 1)
axs[0].set_xlabel("progress of the trip at the cut")
axs[0].set_ylabel("share of training samples")
axs[0].set_title("How often is the crew's destination right?")
axs[0].legend(fontsize=8, loc="lower right")
axs[1].hist(np.clip(eta_err, -2, 2), bins=60, color=BLUE)
axs[1].set_xticks(np.log([1 / 4, 1 / 2, 1, 2, 4]))
axs[1].set_xticklabels(["4x early", "2x early", "exact", "2x late", "4x late"])
axs[1].set_xlabel("crew ETA / true hours left (log scale)")
axs[1].set_title("How good is the crew's ETA?")
plt.tight_layout()
plt.show()
within = np.mean(np.abs(eta_err) < np.log(1.25))
print(f"Takeaway: the typed destination points to the true next stop on {right.mean():.0%} of "
      f"the samples; {1 - eta_ok.mean():.0%} have no future ETA, and a given ETA is within 25 % "
      f"of the truth on {within:.0%} of them. Valuable, far from certain: the track has a lot "
      "to add, and a model must learn when to overrule the crew.")

# %% [markdown]
# ## 3. The task and the data format
#
# Each set is an `AISData` with two tables sharing `sample_id`:
#
# - `samples`: one row per ship and cut (ship, trip so far, crew fields).
#   In train also the targets: `pos_x_{h}h`, `pos_y_{h}h` (km) for h in
#   1, 2, 4, 8, 16, 24, `pos_ok_{h}h` (False: the position falls in a radio
#   gap of more than 2 h, left out of the score), and the next stop
#   `y_port` with the hours left `y_hours` (useful to build models, and the
#   targets of the optional table).
# - `points`: the track up to the cut (`dt_h` <= 0, `x_km`, `y_km`,
#   `lat`, `lon`, `sog`, `cog`, `heading`, `nav`).
#
# **Where a ship is cut.** The test sets are **calendar snapshots**: at
# random instants (about one every 4 hours over the test weeks) every ship
# at sea is a candidate, and each ship keeps one of its snapshots. This is
# what an operator sees looking at the sea. Training trips are cut once,
# uniformly over the trip.
#
# **A prediction** is an array `X` of shape `(n, 25, 6, 2)`: 25 scenarios,
# 6 horizons, (x, y) in km. After its arrival (a berth, or an exit of the
# covered area) a ship stays at its arrival point. Optional: the table
# `predict_proba(data) -> (n, 82, 13)` of next stop x hours left, the task
# of version 3 (scored apart; without it, as the uniform table).

# %%
print(train.samples.filter(regex="^(ship_type|elapsed_h|crew_|pos_.*_(1|24)h)").head(3).T)
print(train.points[train.points.sample_id == train.samples.sample_id[0]].tail(3))

# %% [markdown]
# ## 4. The metric, and why not the obvious ones
#
# The score is the **energy score** of the 25 scenarios $X_1..X_M$ against
# the observed positions $y$ (12 coordinates), averaged over ships, lower is
# better:
#
# $$\mathrm{ES} = \frac1M\sum_m \lVert X_m - y\rVert - \frac1{2M^2}\sum_{m,m'}\lVert X_m - X_{m'}\rVert$$
#
# - The first term pulls the scenarios towards the truth, the second pays
#   them for spreading: it is **strictly proper** (Gneiting and Raftery,
#   2007), so the best cloud is the true distribution; neither over- nor
#   under-confidence pays.
# - The 12 coordinates are scored **jointly**: scenarios must be whole
#   trajectories, not six independent clouds (section 7 measures it).
# - With $1/(2M^2)$ (not $1/(2M(M-1))$) it stays proper when the 25 points
#   are chosen rather than drawn.
#
# The obvious alternatives fail, and the simulation below shows how. At a
# fork, a ship goes east with probability 0.6 and north with 0.4. Compare
# five forecasts with the energy score, with the **distance of the mean
# path** (a point forecast's error, ADE) and with **minADE** (the error of
# the best of the 25 scenarios, the usual score of trajectory prediction):

# %%
h = HORIZONS_H.astype(float)
east = np.c_[20 * h, 0 * h]
north = np.c_[0 * h, 20 * h]
rng = np.random.default_rng(0)


def fc(kind):
    if kind == "honest 15 east / 10 north":
        return np.array([east] * 15 + [north] * 10)
    if kind == "all east (confident)":
        return np.array([east] * 25)
    if kind == "mean path (one line)":
        return np.array([0.6 * east + 0.4 * north] * 25)
    if kind == "spray (25 directions)":
        a = np.linspace(0, 2 * np.pi, 25, endpoint=False)
        return np.stack([np.c_[20 * h * np.cos(t), 20 * h * np.sin(t)] for t in a])
    if kind == "honest, horizons shuffled":
        X = fc("honest 15 east / 10 north")
        return np.stack([X[rng.permutation(25), j] for j in range(6)], 1)


rows = {}
for kind in ["honest 15 east / 10 north", "all east (confident)", "mean path (one line)",
             "spray (25 directions)", "honest, horizons shuffled"]:
    X = fc(kind)[None]
    sc = {}
    for name, f in [("energy score", lambda Y: energy_score(Y, X, scale=None)[0]),
                    ("ADE of the mean path", lambda Y: np.linalg.norm(X[0].mean(0) - Y[0], axis=1).mean()),
                    ("minADE (best scenario)", lambda Y: np.linalg.norm(X[0] - Y[0][None], axis=2).mean(1).min())]:
        sc[name] = 0.6 * f(east[None]) + 0.4 * f(north[None])
    rows[kind] = sc
sim = pd.DataFrame(rows).T.round(1)
print(sim)
print("Takeaway: the energy score ranks the honest 60/40 cloud first. The point error prefers "
      f"'{sim['ADE of the mean path'].idxmin()}', a route no ship takes; minADE prefers "
      f"'{sim['minADE (best scenario)'].idxmin()}', which says nothing. Only a proper score "
      "rewards the forecast a planner can use.")

# %% [markdown]
# **Flaw / parade: the far horizons swamped the score.** In km, an error at
# +24 h is ten times one at +1 h, and enters the norm squared. Before
# looking at any ranking, we fixed a rule (`analysis/experiments/round5/PREREG_weighting.md`):
# if +16 h and +24 h carry more than 75 % of the squared norm on a training
# block, scale each horizon by the error of the "ship stays still" forecast.
# They carried 77 %, so each horizon is divided by `SCALE_KM` (the RMS
# distance travelled by training ships in that time):

# %%
rule = CHK["r5_drift"]["weighting_rule"]
print("share of the squared norm by horizon, unscaled:", rule["share_equal"])
print("share of the squared norm by horizon, scaled:  ", rule["share_inv_s_h"])
print("SCALE_KM =", list(SCALE_KM))
print(f"Takeaway: unscaled, +16/+24 h made {rule['S_16_24']:.0%} of the score; scaled, every "
      f"horizon weighs {min(rule['share_inv_s_h']):.0%} to {max(rule['share_inv_s_h']):.0%}. The "
      "leaderboard also shows the energy score in km and the short and long horizons apart.")

# %% [markdown]
# **Flaw / parade: "true" positions inside radio gaps.** A position between
# two reports is interpolated in a straight line; inside a long gap the
# line can cut a cape. Labels framed by a gap of more than 2 h are flagged
# (`pos_ok = False`) and left out of the norm (the score is rescaled by
# $\sqrt{6/k}$ for $k$ labels kept; the mask depends on the data only, the
# score stays proper):

# %%
print(f"labels left out: train {1 - oktr.mean():.1%}, public {1 - okpub.mean():.1%}")
gm = CHK["r5_main"]
print("design check (v3 build): ES km of the baselines on all labels and without the "
      "labels in gaps > 2 h:")
print(pd.DataFrame({"all labels": {k: v[1] for k, v in gm["ES"].items()},
                    "gaps > 2 h left out": {k: v[1] for k, v in
                                            gm["rank_on_good_labels"]["mask_gap_gt_2h"].items()}}
                   ).round(1))
print("Takeaway: the flagged labels are a few percent and do not change the ranking; "
      "leaving them out costs nothing and removes the worst interpolations.")

# %% [markdown]
# ## 5. The split, and checks that it does not leak
#
# **What is held out.** The test ships are **later** than every training
# trip (trained on June to October, tested on November to early December),
# and **15 % of the ships never appear in training**. Public and private
# test sets are split at random **by ship**.
#
# **Flaw / parade: the end of the window.** In our first build, a test trip
# had to depart and arrive inside the test window; at the last instants,
# only long trips could qualify. Measured on the whole moving fleet at the
# test instants:

# %%
sel = CHK["r5_select"]
wk = {int(k): v for k, v in sel["eligible_share_by_week"].items()}
print("share of the ships at sea that could become a test sample, by week:",
      {k: f"{v[0]:.0%}" for k, v in wk.items()})
print("Takeaway: the last week fell to "
      f"{wk[max(wk)][0]:.0%}. The test instants now stop 7 days (the longest trip) before the "
      "end of the data, and a trip may have departed before the test window: every ship at "
      "sea at an instant is a candidate, whatever its departure or its length.")

# %% [markdown]
# Which ships can never be a sample? Those not on a trip between two known
# places (a berth or an exit), for instance heading to an anchorage.
# Measured composition of the moving fleet against the eligible ships:

# %%
ca, ce = sel["composition_all_moving"], sel["composition_eligible"]
print(pd.DataFrame({"all moving": ca["type"], "eligible": ce["type"]}).round(3))
print(f"Takeaway: {sel['status_share']['eligible']:.0%} of the moving ship-instants are "
      "eligible; the largest gap is passenger ships "
      f"({ca['type']['Passenger']:.0%} vs {ce['type']['Passenger']:.0%}, under the 10-point "
      "alarm the reviewers set). The test is about trips between ports and exits, as stated.")

# %% [markdown]
# **Cross-validation on the platform.** The test is the *future*, with one
# sample per ship and a third of new ships. The platform validates the same
# way (`benchmark_utils/cv.py`): on a later block of days, training on what
# had arrived 3 days before, 10 % of the ships kept out. Why it matters, on
# the kNN baseline (B3, fast): a random split puts trips of the same ship,
# days apart, on both sides.

# %%
from sklearn.model_selection import KFold  # noqa: E402

from benchmark_utils.cv import ForwardChain  # noqa: E402
from knn_tracks import KNNTracks  # noqa: E402


def cv_es(splitter):
    out = []
    for tr, va in splitter.split(train.samples):
        m = KNNTracks(meta).fit(train.subset(tr))
        v = train.subset(va)
        Y, ok = positions(v.samples)
        out.append(energy_score(Y, m.predict(v), ok).mean())
    return np.mean(out)


t0 = time.time()
naive = cv_es(KFold(3, shuffle=True, random_state=0))
fwd = cv_es(ForwardChain(3))
m_knn = KNNTracks(meta).fit(train)
test_score = energy_score(Ypub, m_knn.predict(public), okpub).mean()
print(f"B3 kNN: CV random split {naive:.3f} | CV forward chaining {fwd:.3f} | public test "
      f"{test_score:.3f}   ({time.time() - t0:.0f} s)")
gap = fwd - naive
print("Takeaway: " + (f"the random split flatters the model by {gap:.3f}: with the same ship "
                      "days apart on both sides, it scores a memory, not a forecast."
                      if gap > 0.02 else f"on this baseline the two splits agree ({gap:+.3f}): "
                      "forward chaining stays the CV shaped like the test (later days, new "
                      "ships), for models that do remember ships.")
      + f" Both CV levels differ from the public score ({test_score:.3f}): training cuts are "
      "uniform over the trip, test cuts are snapshots, not the same mix of situations; "
      "compare models on one set, not levels across sets.")

# %% [markdown]
# **No look-ahead in the inputs.** Every input is known at the cut: the
# track stops at the cut, the crew fields are the last ones broadcast
# before it. The organizer checks (full, non-anonymized data):

# %%
for k, v in ORG["leakage"].items():
    print(f"{k:58s} {v}")
assert train.points.dt_h.max() <= 0 and public.points.dt_h.max() <= 0
assert not set(train.samples.sample_id) & set(public.samples.sample_id)
for test_set in (public, private):  # one sample per ship: no chaining
    assert test_set.samples.ship_id.is_unique
print("Takeaway: no trip is shared, no test trip overlaps a training trip of its ship, "
      "and no input looks past the cut.")

# %% [markdown]
# **Leaks found and closed in earlier versions** (measured before being
# fixed; `analysis/experiments/`): chaining a ship's test trips (0.25 nats
# gained, fixed by one sample per ship); a cut between 10 % and 90 % of the
# trip that bounded the time left (fixed by calendar snapshots); a
# congestion input that dated a sample to 3 hours (dropped); crew fields
# that could date a trip (ETA given in hours from the cut, digits removed).
#
# **The one attack a split cannot stop: looking the answer up.** The test
# weeks are public AIS data; the last point of a test sample finds the ship
# in the archive in almost every case:

# %%
ra = ORG["audit"]["reidentification"]
u, n = ra["v3_unique_and_correct"]
print(f"test samples identified from their last point: {u}/{n} ({u / n:.0%})")
print("Takeaway: public data cannot hide the future of a past trip. The **official final "
      "ranking is the time capsule** (docs/time_capsule.md): after the close, the frozen "
      "submissions are re-run on ships at sea after the close, which no archive held. The "
      "live leaderboard is a practice ranking; the code of the top entries is read.")

# %% [markdown]
# ## 6. Baselines: the data can answer the question
#
# Six baselines in `benchmark/solvers/`, from the floor to a strong model:
#
# | solver | idea |
# |---|---|
# | `B0-static` | the ship stays where it is |
# | `B1-dead-reckoning` | straight on at the current speed and course |
# | `B2-hgb-point` | 12 gradient-boosted regressors of the displacement (crew fields included): one path, repeated |
# | `B3-knn-wake` | the 25 training ships nearest in position, speed and course: what they did next |
# | `B4-port-then-track` | the v3 port x time model draws 25 (next stop, hours left); for each, a real training track with that outcome is borrowed |
# | `B5-sea-lane` (sample submission) | B4, with the borrowed track matched on motion too, its offset fading with the horizon, and the 25 outcomes stratified |
#
# The organizers ran them through the platform code (3 forward-chaining
# folds, then a fit on the whole training set for the test sets):

# %%
res = pd.DataFrame(ORG["baselines"]).T
order = ["B0-static", "B1-dead-reckoning", "B2-hgb-point", "B3-knn-wake",
         "B4-port-then-track", "B5-sea-lane"]
res = res.loc[[o for o in order if o in res.index]]
cols = ["es_cv", "es_public", "es_private", "es_km_public", "es_km_private", "es_short_private",
        "es_long_private", "es_private_A", "es_private_B", "cover80_private", "nll_private",
        "train_time"]
print("nll_private = 6.972 = log(82 x 13): no port table given, scored as the uniform table.")
res[cols].round(3)

# %%
fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.3))
colors = dict(zip(order, [MUTE, MUTE, BLUE, BLUE, VIOLET, VIOLET]))
for ax, col, unit, title in ((axs[0], "es_private", "", "Score (horizons scaled), private"),
                             (axs[1], "es_km_private", " km", "Energy score in km, private")):
    v = res[col]
    ax.barh(v.index[::-1], v.values[::-1], color=[colors[k] for k in v.index[::-1]])
    for i_, x in enumerate(v.values[::-1]):
        ax.text(x * 1.01, i_, f"{x:.3g}{unit}", va="center", fontsize=8, color=INK)
    ax.set_title(title)
    ax.set_xlabel("lower is better")
axs[1].set_yticklabels([])
plt.tight_layout()
plt.show()
b, bk = res.es_private, res.es_km_private
second = b.drop("B5-sea-lane").idxmin()
print(f"Takeaway: B5 leads on both scales (score {b['B5-sea-lane']:.3f}, {bk['B5-sea-lane']:.0f} km; "
      f"the floor B0: {b['B0-static']:.3f}, {bk['B0-static']:.0f} km). Flaw / parade, the "
      "straight line: in km, B1 is " + ("worse" if bk["B1-dead-reckoning"] > bk["B0-static"] else "better")
      + " than not moving at all (ships turn, slow down and berth); with horizons scaled it is "
      + ("better" if b["B1-dead-reckoning"] < b["B0-static"] else "worse")
      + ", because it is good in the first hours. The point forecast B2 pays for having no "
      f"spread on both scales. Second place goes to {second} on the official score and to "
      f"{bk.drop('B5-sea-lane').idxmin()} in km: the kNN reads the motion (best on short "
      "horizons), B4 the destination (best on long ones). This is why the score scales the "
      "horizons, by a rule fixed before any ranking, and why the leaderboard shows both.")

# %% [markdown]
# ### The sample submission, step by step
#
# B5 fits the port x time model once (a couple of minutes on a laptop); B4
# is the same fitted model with the three B5 changes turned off, so the two
# can be compared on the same draws.

# %%
from benchmark_utils.port_track import PortThenTrack  # noqa: E402
from sea_lane import SeaLane  # noqa: E402

t0 = time.time()
b5 = SeaLane(meta).fit(train)
X5 = b5.predict(public)
b4 = PortThenTrack(meta)
b4.port_, b4.lib_, b4.box_ = b5.port_, b5.lib_, b5.box_
X4 = b4.predict(public)
print(f"fit + predict in {time.time() - t0:.0f} s")
sc5, sc4 = track_scores(public.samples, X5, "public"), track_scores(public.samples, X4, "public")
print(pd.DataFrame({"B4": sc4, "B5": sc5}).round(3).T[["es_public", "es_km_public", "es_short_public",
                                                       "es_long_public", "cover80_public"]])

# %%
e4, e5 = energy_score(Ypub, X4, okpub), energy_score(Ypub, X5, okpub)
gain = e4 - e5
pick = {"a fork: B5 hedges two routes": None, "the crew string is wrong": None,
        "a ship never seen in training": None}
spread = np.linalg.norm(X5[:, :, 5] - X5[:, :, 5].mean(1, keepdims=True), axis=2).mean(1)
crew_top = CrewEncoder(K).fit(train.samples).transform(public.samples)
cw = (crew_top[1] > 0) & (crew_top[0].argmax(1) != public.samples.y_port.to_numpy())
new = ~public.samples.ship_id.isin(set(train.samples.ship_id)).to_numpy()
med = np.median(e5)
cand = {list(pick)[0]: np.argsort(-spread * (e5 < med)),
        list(pick)[1]: np.argsort(e5 + 1e6 * ~cw),
        list(pick)[2]: np.argsort(np.abs(e5 - med) + 1e6 * ~new)}
X0p = public.last_point()[["x_km", "y_km"]].to_numpy()
fig, axs = plt.subplots(1, 3, figsize=(12, 4.4))
for ax, (title, idx) in zip(axs, cand.items()):
    i = idx[0]
    c = X0p[i]
    r = max(60, np.abs(np.r_[X5[i].reshape(-1, 2), Ypub[i]] - c).max() + 15)
    draw_land(ax, (c[0] - r, c[0] + r), (c[1] - r, c[1] + r))
    for m in range(M_SCENARIOS):
        ax.plot(np.r_[c[0], X5[i, m, :, 0]], np.r_[c[1], X5[i, m, :, 1]], color=ORANGE,
                lw=0.8, alpha=0.45)
    tr_ = public.points[public.points.sample_id == public.samples.sample_id[i]]
    ax.plot(tr_.x_km, tr_.y_km, color=INK, lw=1.6)
    ax.plot(np.r_[c[0], Ypub[i, :, 0]], np.r_[c[1], Ypub[i, :, 1]], "o-", color=GREEN, lw=2, ms=3)
    pct = (e5 < e5[i]).mean()
    ax.set_title(f"{title}\nES {e5[i] * 1:.2f} (percentile {pct:.0%})", fontsize=9)
plt.tight_layout()
plt.show()
print("Takeaway: B5's 25 scenarios (orange) follow real lanes from the ship's track (black); "
      "green is where it really went. The cases are picked by rule (widest spread below "
      "the median score, best case with a wrong crew string, a median new ship), with their "
      "percentile of error: not cherry-picked successes.")

# %% [markdown]
# ## 7. Can the evaluation answer the question?
#
# **Do two strong, close models separate?** B4 and B5 differ by details;
# the paired difference over ships, with a bootstrap by **snapshot**
# (ships seen at the same instant share weather and traffic; the instant
# is approximated by weekday and hour, the only clock given):

# %%
snap = pd.factorize(public.samples.weekday.astype(str) + "-" + public.samples.hour.astype(str))[0]
uniq, inv = np.unique(snap, return_inverse=True)
boot = []
for _ in range(1000):
    w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv]
    boot.append(np.average(gain, weights=w))
se_iid = gain.std(ddof=1) / np.sqrt(len(gain))
se_blk = np.std(boot)
print(f"B4 - B5 = {gain.mean():.3f}   SE by ship {se_iid:.3f}   SE by snapshot {se_blk:.3f}   "
      f"z = {gain.mean() / se_blk:.1f}")
print(f"Takeaway: two strong models sharing the same port model are {gain.mean() / se_blk:.0f} standard "
      "errors apart: the test separates close strong models, not just good from bad.")

# %% [markdown]
# **Is 25 enough?** The scenarios are random draws: redrawing them moves a
# score by sampling noise. Ten redraws of B4 and B5:

# %%
r4, r5 = [], []
for seed in range(10):
    b4.seed = b5.seed = seed
    r4.append(energy_score(Ypub, b4.predict(public), okpub).mean())
    r5.append(energy_score(Ypub, b5.predict(public), okpub).mean())
b4.seed = b5.seed = 0
r4, r5 = np.array(r4), np.array(r5)
print(f"B4 {r4.mean():.4f} +- {r4.std(ddof=1):.4f}   B5 {r5.mean():.4f} +- {r5.std(ddof=1):.4f}")
print(f"Takeaway: the redraw noise is {max(r4.std(ddof=1), r5.std(ddof=1)) / (r4.mean() - r5.mean()):.0%} "
      "of the gap between them (the reviewers' alarm was 20 %); 25 scenarios are enough to rank.")

# %% [markdown]
# **Does the score see trajectories, or six clouds?** Shuffle B5's
# scenarios independently at each horizon: same six clouds, broken
# trajectories. A score blind to the dependence would not move:

# %%
Xs = X5.copy()
for j in range(6):
    Xs[:, :, j] = X5[np.arange(len(X5))[:, None], rng.permuted(np.tile(np.arange(25), (len(X5), 1)), axis=1), j]
dES = energy_score(Ypub, Xs, okpub) - e5
dVS = variogram_score(Ypub, Xs, okpub) - variogram_score(Ypub, X5, okpub)
for nm, dd in (("energy score", dES), ("variogram score", dVS)):
    print(f"{nm:16s} worse by {dd.mean():.3f}  (z = {dd.mean() / (dd.std(ddof=1) / np.sqrt(len(dd))):.0f})")
print("Takeaway: both scores punish broken trajectories, far beyond noise: the ranking rewards "
      "scenarios that move like ships. The variogram score is on the leaderboard as a "
      "diagnostic.")

# %% [markdown]
# **Short and long horizons tell different stories.** The ranking by
# horizon (energy score in km, public set), from the organizer runs:

# %%
ph = res[[f"es_km_{hh}h_public" for hh in HORIZONS_H]].round(1)
ph.columns = [f"+{hh} h" for hh in HORIZONS_H]
print(ph)
best_short = res.es_short_public.idxmin()
print(f"Takeaway: at +1 h the best is {ph['+1 h'].idxmin()}, at +24 h {ph['+24 h'].idxmin()}; "
      f"on the short horizons together {best_short}. Reading the motion wins the first hours, "
      "knowing the destination wins the day: a model must do both, and the leaderboard shows "
      "both.")

# %% [markdown]
# **Calibration: when B5 says 80 %, is it right 80 % of the time?** For
# each horizon, rank the 25 scenarios and the truth by how central they are
# (mean distance to the others); the truth should fall in the central 80 %
# four times out of five.

# %%
cov = {nm: central_coverage(Ypub, X, okpub) for nm, X in (("B4", X4), ("B5", X5), ("B3 kNN", m_knn.predict(public)))}
fig, ax = plt.subplots(figsize=(6.5, 3))
for (nm, c), col in zip(cov.items(), (BLUE, VIOLET, AQUA)):
    ax.plot([f"+{hh} h" for hh in HORIZONS_H], c, "o-", color=col, lw=2, label=nm)
ax.axhline(0.8, color=RED, ls="--", lw=1)
ax.text(5.1, 0.8, "calibrated", color=RED, fontsize=8, va="center")
ax.set_ylim(0.5, 1)
ax.set_ylabel("truth inside the central 80 %")
ax.set_title("Coverage of the central 80 % region")
ax.legend(fontsize=8)
plt.show()
print(f"Takeaway: B5 covers {cov['B5'].mean():.0%} on average: "
      + ("its clouds are a little too wide, room for a sharper model (the energy score rewards it)."
         if cov["B5"].mean() > 0.83 else "close to calibrated." if cov["B5"].mean() > 0.77 else
         "its clouds are too narrow: overconfident."))

# %% [markdown]
# **Do public and private agree, and does the ranking survive time?** The
# baselines on both test sets, and (design check, organizer data) models
# trained on June-July and scored one to four months later:

# %%
print("same ranking public / private:", list(res.es_public.rank()) == list(res.es_private.rank()))
dr = CHK["r5_drift"]
print(pd.DataFrame({k: dr[k]["equal"] for k in ("aug", "sep", "oct", "test_nov_dec")}).round(1))
print("Takeaway: the order of the baselines is the same on both test sets and on every month "
      "from August to December; scores drift by about 10 % over four months, the gaps do not. "
      "The time capsule (April) measures the same thing further away.")

# %% [markdown]
# **New ships.** A third of the test ships never appear in training. The
# score of each group (private, organizer runs):

# %%
print(res[["es_private_A", "es_private_B"]].round(3).rename(
    columns={"es_private_A": "ships seen in training", "es_private_B": "new ships"}))
dAB = (res.es_private_B - res.es_private_A).drop(["B0-static", "B1-dead-reckoning"])
print(f"Takeaway: new ships cost from {dAB.min():+.3f} ({dAB.idxmin()}) to {dAB.max():+.3f} "
      f"({dAB.idxmax()}), small next to the gaps between models: the lanes, not the ship's "
      "identity, carry most of the signal. (The two groups do not sail the same trips, so "
      "raw levels are not strictly comparable.)")

# %% [markdown]
# ## 8. Submit
#
# 1. Copy `benchmark/solvers/sea_lane.py` to `my_submission/submission.py`
#    (one file; it may import `benchmark_utils`).
# 2. Improve it. Ideas: read the crew string better (UN/LOCODEs, port
#    names, "A>B" routes), learn when to distrust it, use the whole track
#    (the baseline matches on the last point), generate tracks with a
#    network trained directly on the energy score, sharpen the clouds (B5
#    over-covers), handle ferries and berthing better... and keep 25
#    scenarios that look like ships.
# 3. Check it locally, with the very code of the server:
#
# ```bash
# benchopt run benchmark --config local_config.yml -s my_submission/submission.py
# ```
#
# 4. Zip the folder (`submission.py` at the root, plus any weights) and
#    upload it on Codabench. One hour of computation, 5 submissions a day.
#
# Good luck, and fair winds.
