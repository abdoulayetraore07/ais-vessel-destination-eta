# %% [markdown]
# # Port Oracle: probabilistic destination and arrival of ships
#
# **Starting kit of the Codabench challenge** (DataCamp, M2 Data Science, IP Paris).
#
# A commercial ship is sailing through Danish waters. From the track it has
# sailed so far, and from what its crew typed in its AIS message, can we
# tell **where it will stop next** and **in how many hours**, with honest
# uncertainty? The crew is often right, sometimes stale, sometimes silent:
# a good model must know **when to believe the humans**.
#
# ![A ship in mid-trip, and the model's bets as it sails](starting_kit_assets/demo.gif)
#
# *Above: the sample submission, on a trip by a ship it never saw. Orange
# arcs are its bets on the next stop (thicker = more likely); green is the
# truth. The [interactive viewer](viz/viewer.html) lets you replay 40 such
# trips.*
#
# This notebook makes the case for the challenge in three points, the three
# questions a good challenge must answer:
#
# 1. **Is the data interesting?** (section 1)
# 2. **Is the question interesting, and can this data answer it?** (sections 2-3, 6)
# 3. **Can the evaluation answer the question?** (sections 4-5, 7)
#
# Then section 8 shows how to submit. Every figure ends with its takeaway in
# bold.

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
from benchmark_utils.data import load_meta, load_split, tabular_features  # noqa: E402
from benchmark_utils.metric import (N_BINS, P_MIN, TIME_EDGES, all_scores,  # noqa: E402
                                    per_sample_nll, time_bin)
from benchmark_utils.baselines import Prior  # noqa: E402

DATA = Path(os.environ.get("BENCHOPT_DATA_HOME", ROOT / "benchmark" / "data")) / "real"
ASSETS = ROOT / "starting_kit_assets"
ORG = json.loads((ASSETS / "organizer_results.json").read_text())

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
K = len(classes)
print(f"train {len(train)} trips, public {len(public)}, private {len(private)}; "
      f"K = {K} destinations x {N_BINS} time bins")

# %% [markdown]
# ## 1. The data
#
# **Source.** The Danish Maritime Authority (DMA) publishes every AIS
# message received by its coastal stations: [aisdata.ais.dk](http://aisdata.ais.dk/),
# one file per day, about 17 million messages and 3 GB of CSV a day. The
# conditions for the use of Danish public data allow reuse, redistribution
# and commercial use, with attribution: *the data contain data from the
# Danish Maritime Authority*.
#
# **From messages to trips.** The organizer pipeline (`pipeline/`) reads
# six months of it, keeps the reports of large ships (class A), detects
# their stops, clusters the stops into ports, and cuts each trip at a random
# moment. What you get is far from the raw stream, and far from a toy:

# %%
d = ORG["data"]
units = pd.DataFrame({
    "set": ["train", "public test", "private test"],
    "trips": [len(train), len(public), len(private)],
    "ships": [train.samples.ship_id.nunique(), public.samples.ship_id.nunique(),
              private.samples.ship_id.nunique()],
})
print(f"Raw data: {d['n_days']} days, {d['first_day']} to {d['last_day']}, "
      f"{d['n_raw_reports'] / 1e9:.2f} billion AIS messages, "
      f"{d['raw_zip_gb']:.0f} GB of zip files.")
print(f"After the pipeline: {ORG['dataset']['n_trips_before_cap']} trips, "
      f"{ORG['dataset']['n_trips_after_cap']} after capping ferries "
      "(2 trips per ship and week) and keeping one calendar snapshot per "
      f"ship in the test sets; {len(train) + len(public) + len(private)} "
      "keep at least one position before the cut.")
units

# %% [markdown]
# The independent unit is the **ship**: trips of one ship share its size,
# its routes and its habits. Most ships make only a few trips, while a few
# liners make many: the cap of 2 trips per ship and week keeps scheduled
# ferries from making most of the data.

# %%
import matplotlib.patches as mpatches  # noqa: E402
from matplotlib.collections import PatchCollection  # noqa: E402

land = json.loads((ASSETS / "land_dk.geojson").read_text())["geometry"]
KX = np.cos(np.radians(56))


def draw_land(ax):
    polys = land["coordinates"] if land["type"] == "MultiPolygon" else [land["coordinates"]]
    patches = [mpatches.Polygon(np.c_[np.array(p[0])[:, 0] * KX, np.array(p[0])[:, 1]])
               for p in polys]
    ax.add_collection(PatchCollection(patches, fc="#eef0f2", ec="#b8c2cc", lw=0.4))
    ax.set_xlim(3.5 * KX, 16.5 * KX)
    ax.set_ylim(53.4, 59.4)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


fig, ax = plt.subplots(figsize=(9, 5.4))
draw_land(ax)
pts = train.points.sample(min(len(train.points), 300_000), random_state=0)
ax.scatter(pts.lon * KX, pts.lat, s=0.15, color=BLUE, alpha=0.08, rasterized=True,
           label="observed tracks (sample of points)")
ports = classes[classes.kind == "berth"]
gates = classes[classes.kind == "gate"]
size = 10 + 200 * ports.n_train / ports.n_train.max()
ax.scatter(ports.lon * KX, ports.lat, s=size, color=ORANGE, edgecolor="white", lw=0.8,
           zorder=3, label="ports (size: training trips)")
ax.scatter(gates.lon * KX, gates.lat, s=60, marker="D", color=VIOLET, edgecolor="white",
           lw=0.8, zorder=3, label="exits of the area")
for r in ports.nlargest(8, "n_train").itertuples():
    ax.annotate(r.name.split("(")[-1].rstrip(")"), (r.lon * KX, r.lat), xytext=(5, 3),
                textcoords="offset points", fontsize=8, color=INK)
for r in gates.itertuples():
    ax.annotate(r.name, (r.lon * KX, r.lat), xytext=(5, -9), textcoords="offset points",
                fontsize=7.5, color=MUTE)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=8, frameon=False,
          markerscale=1)
ax.set_title(f"Training tracks, the {len(ports)} ports and {len(gates)} exits to predict")
plt.show()
print("Takeaway: traffic is dense and structured, along a few corridors (the Great Belt, "
      "the Sound, the Skagerrak), which makes the destination learnable but not trivial.")

# %%
s = train.samples
fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
vc = s.ship_type.value_counts()
axs[0].barh(vc.index[::-1], vc.values[::-1], color=BLUE)
axs[0].set_title("Trips by ship type")
axs[0].set_xlabel("training trips")
dur = s.elapsed_h + s.y_hours
axs[1].hist(np.log10(dur), bins=40, color=BLUE)
axs[1].set_xticks(np.log10([1, 3, 10, 30, 100, 168]))
axs[1].set_xticklabels(["1", "3", "10", "30", "100", "168"])
axs[1].set_title("Trip duration")
axs[1].set_xlabel("hours (log scale)")
axs[1].set_ylabel("trips")
kinds = classes.set_index("class_id").kind.reindex(s.y_port).fillna("other").value_counts()
axs[2].bar(kinds.index, kinds.values, color=[ORANGE if k == "berth" else VIOLET if k == "gate" else MUTE
                                              for k in kinds.index])
axs[2].set_title("Kind of next stop")
axs[2].set_ylabel("training trips")
plt.tight_layout()
plt.show()
print(f"Takeaway: trips last from 1 hour to a week (median {dur.median():.0f} h); "
      f"{(kinds.get('gate', 0) / len(s)):.0%} of them end by leaving the area: "
      "most of the traffic is transit, so the exits are destinations too.")

# %% [markdown]
# ## 2. The question: who needs this forecast?
#
# Ports, pilots, tugs, terminals and traffic centres plan with the arrival
# of ships. Every ship broadcasts a *Destination* and an *ETA* typed by its
# crew, and you get both (as last broadcast before the cut, in `crew_dest`
# and `crew_eta_h`). But they are free text typed by hand: codes ("DKAAR"),
# names ("AARHUS"), variants ("DK AAR"), routes ("SKAW>GDANSK"), or nothing
# useful ("FOR ORDERS"); the ETA is missing or already past on part of the
# trips. The track, on the other hand, never lies about where the ship is,
# but a ship in the middle of the Kattegat can still go two ways.
#
# So the question is a **fusion** question: **what does the movement add to
# what the crew says, and when should a model overrule the humans?** The
# useful answer is a **distribution**, not a single guess, and the task is
# hard in an interesting way: early in a trip several destinations remain
# possible, the time left depends on the destination, and some ships are new.

# %%
from benchmark_utils.baselines import CrewEncoder  # noqa: E402

s = train.samples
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
axs[0].set_ylabel("share of training trips")
axs[0].set_title("How often is the crew's destination right?")
axs[0].legend(fontsize=8, loc="lower right")
axs[1].hist(np.clip(eta_err, -2, 2), bins=60, color=BLUE)
axs[1].set_xticks(np.log([1 / 4, 1 / 2, 1, 2, 4]))
axs[1].set_xticklabels(["4x early", "2x early", "exact", "2x late", "4x late"])
axs[1].set_xlabel("crew ETA / true hours left (log scale)")
axs[1].set_ylabel("training trips")
axs[1].set_title("How good is the crew's ETA?")
plt.tight_layout()
plt.show()
within = np.mean(np.abs(eta_err) < np.log(1.25))
print(f"Takeaway: the typed destination points to the true next stop on {right.mean():.0%} of "
      f"the trips (from {g.right.iloc[0]:.0%} early to {g.right.iloc[-1]:.0%} late in the trip); "
      f"{1 - eta_ok.mean():.0%} of the trips have no future ETA, and when there is one it is "
      f"within 25 % of the truth on {within:.0%} of them. Valuable, but far from certain: "
      "the movement has a lot to add.")

# %%
first = train.samples.groupby("y_port").size().sort_values(ascending=False)
cum = first.cumsum() / first.sum()
fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(np.arange(1, len(cum) + 1), cum.values, color=BLUE, lw=2)
ax.set_xlabel("number of destinations, most frequent first")
ax.set_ylabel("share of training trips")
ax.set_title("How concentrated are the destinations?")
ax.set_ylim(0, 1.02)
plt.show()
print(f"Takeaway: the top 5 destinations cover {cum.iloc[4]:.0%} of the trips: "
      "guessing the frequent ones is not enough, the long tail matters.")

# %% [markdown]
# ## 3. The task and the data format
#
# Each set is an `AISData` with two tables sharing `sample_id`:
# `samples` (one row per trip, the targets `y_port` and `y_hours` in
# train) and `points` (the track up to the cut).
#
# **Where a trip is cut.** The test sets are **calendar snapshots**: at
# random instants (about one every 4 hours over the test weeks), every
# ship at sea is a candidate, and each ship keeps one of its snapshots at
# random. This is what an operator sees when looking at the sea: long trips
# are met more often than short ones, and many ships share each instant.
# Training trips are cut once, uniformly over the trip; a model may weigh
# them by duration to look like the test (the CV score does).

# %%
print(train.samples.head(3).T)
print(train.points[train.points.sample_id == train.samples.sample_id[0]].tail(4))

# %% [markdown]
# A prediction is a table `P` of shape `(n, K, 13)`: for each trip, the
# probability of each (destination, time bin). The bins of hours left:

# %%
print([f"{a:g}-{b:g}" if np.isfinite(b) else f">{a:g}" for a, b in zip(TIME_EDGES[:-1], TIME_EDGES[1:])])
fig, ax = plt.subplots(figsize=(7, 2.8))
yb = time_bin(train.samples.y_hours)
ax.bar(range(N_BINS), np.bincount(yb, minlength=N_BINS), color=BLUE)
ax.set_xticks(range(N_BINS))
ax.set_xticklabels([f"{a:g}" for a in TIME_EDGES[:-1]])
ax.set_xlabel("hours left (bin start)")
ax.set_ylabel("training trips")
ax.set_title("Hours left at the cut")
plt.show()
counts = np.bincount(yb, minlength=N_BINS)
print(f"Takeaway: the bins are finer where it matters (the last hours); the rarest bin still "
      f"holds {counts.min()} training trips.")

# %% [markdown]
# ## 4. The metric, and why not the obvious one
#
# The score is the **mean negative log-likelihood** (NLL) of the observed
# (destination, bin) pair, floored at `P_MIN = 1e-6`:
#
# $$\text{NLL} = \frac1n\sum_i -\log \max\big(P_{i,k_i,b_i},\,10^{-6}\big)
#  = \underbrace{\frac1n\sum_i -\log P_i(k_i)}_{\text{where}} + \underbrace{\frac1n\sum_i -\log P_i(b_i\mid k_i)}_{\text{when}}$$
#
# - It is **strictly proper**: in expectation, the best table is the true
#   distribution. Over-confidence is punished, hedging when unsure is
#   rewarded: exactly the behaviour a planner needs.
# - It splits exactly into **where** + **when**, both on the leaderboard.
# - It needs no arbitrary weighting between a destination error and a time
#   error, unlike "accuracy + ETA error".
#
# The obvious alternative, top-1 accuracy of the destination plus the mean
# absolute error of the ETA, rewards committing to one guess. The
# simulation below makes it concrete: at a fork where a ship goes to A with
# probability 0.6 and to B with 0.4, a model that always says "A, 100 %"
# has the same accuracy as the honest 60/40 model, but its forecast is
# useless the 40 % of the time the ship goes to B.

# %%
rng = np.random.default_rng(0)
truth = rng.random(10_000) < 0.6               # True: goes to A
for label, pA in [("honest 60/40", 0.6), ("confident 100/0", 1.0), ("hedging 50/50", 0.5)]:
    acc = np.mean(truth == (pA >= 0.5))
    p = np.where(truth, pA, 1 - pA)
    nll = -np.log(np.maximum(p, P_MIN)).mean()
    print(f"{label:16s} accuracy {acc:.2f}   NLL {nll:.2f}")
print("Takeaway: accuracy cannot tell the honest model from the over-confident one; "
      "the NLL can, and ranks the honest model first.")

# %% [markdown]
# **Reference points.** A uniform table scores $\log(K \times 13)$; the
# training prior (`Dummy`, the same table for every ship) does better:

# %%
prior = Prior(meta).fit(train)
uni = np.log(K * N_BINS)
print(f"uniform guess: NLL = log({K} x 13) = {uni:.2f}")
print("Dummy on the public set:", {k: round(v, 3) for k, v in
                                    all_scores(public.samples, prior.predict(public), "public").items()})

# %% [markdown]
# ## 5. The split, and checks that it does not leak
#
# **What is held out.** The test trips are **later** than every training
# trip (trained on June to October, tested on November-December), and
# **15 % of the ships never appear in training**. This mimics deployment:
# a model is trained on the past and used on the future, on ships it may
# never have met. Public and private test sets are split at random **by
# ship**, so the two are independent draws from the same weeks.
#
# **Cross-validation on the platform** is grouped by ship (3 folds): a fold
# model is always scored on ships it never saw. The check below shows why:
# with a naive random split, trips of the same ship sit on both sides and
# the score is optimistic.

# %%
from sklearn.model_selection import GroupKFold, KFold  # noqa: E402

sys.path.insert(0, str(ROOT / "benchmark" / "solvers"))
from knn_wake import WakeKNN  # noqa: E402


def cv_score(splitter, groups=None, n=3):
    out = []
    for tr, va in list(splitter.split(train.samples, groups=groups))[:n]:
        m = WakeKNN(meta).fit(train.subset(tr))
        v = train.subset(va)
        out.append(all_scores(v.samples, m.predict(v), "x")["nll_x"])
    return np.mean(out)


t0 = time.time()
naive = cv_score(KFold(3, shuffle=True, random_state=0))
grouped = cv_score(GroupKFold(3, shuffle=True, random_state=0), train.samples.ship_id)
m_knn = WakeKNN(meta).fit(train)
test_score = all_scores(public.samples, m_knn.predict(public), "x")["nll_x"]
print(f"kNN-wake  CV random split {naive:.3f} | CV by ship {grouped:.3f} | "
      f"public test {test_score:.3f}   ({time.time() - t0:.0f} s)")
print(f"Takeaway: the random split scores {grouped - naive:.2f} nats lower (better) than the "
      "ship-grouped one: with trips of the same ship on both sides, CV flatters the model. "
      "Grouping by ship is the honest CV. (The test months happen to be a little easier than "
      "the training months, so CV and test differ in level, not in ranking.)"
      if naive < grouped else
      "Takeaway: on this baseline the two CV schemes agree; grouping by ship stays the safe "
      "choice, since a model that memorizes ships would gain from a random split.")

# %% [markdown]
# **No look-ahead in the inputs.** Every input is known at the cut: the
# track stops at the cut, the crew fields are the last ones broadcast before
# it, and the origin is the departure. The
# organizer checks (on the full, non-anonymized data) are below.

# %%
leak = ORG["leakage"]
for k, v in leak.items():
    print(f"{k:55s} {v}")
assert train.points.dt_h.max() <= 0 and public.points.dt_h.max() <= 0
assert not set(train.samples.sample_id) & set(public.samples.sample_id)
assert not set(train.samples.sample_id) & set(private.samples.sample_id)
for test_set in (public, private):  # one trip per ship: no chaining (below)
    assert test_set.samples.ship_id.is_unique
print("Takeaway: no trip is shared, the test period starts after the training one, "
      "and no input looks past the cut.")

# %% [markdown]
# **Leaks we found and closed.** Every one was measured before being fixed
# (scripts and numbers in `analysis/experiments/`, `audit_v3.json`).
#
# 1. *Chaining a ship's trips.* In a first build, a ship could have several
#    test trips: the origin of its next trip told where the previous one
#    ended (63 % of the test trips exposed, 0.25 nats gained by exploiting
#    it). Each ship now has **one sample per test set**.
# 2. *The cut gave the horizon away.* Cutting trips between 10 % and 90 % of
#    their duration bounds the time left to [elapsed / 9, 9 x elapsed], a
#    bound that does not exist at sea. Masking the bins outside it gained
#    0.03 (HGB) to 0.21 nats (crew). Calendar snapshots remove it: the cell
#    below shows that the bound no longer holds.
# 3. *A clock in the inputs.* A former input, the number of ships stopped at
#    each port at the cut, dated a sample to about 3 hours: dropped.
# 4. *The crew fields* are taken as last broadcast before the cut; the ETA
#    is given in hours from the cut and digits are removed from the
#    destination, so that neither can date the trip.
#
# Inputs we tested and did **not** ship, because they did not measurably
# help: the traffic around the ship, forecast weather (ECMWF), the age of
# the crew's last edit.

# %%
e, yh = public.samples.elapsed_h, public.samples.y_hours
outside = ((yh < e / 9) | (yh > 9 * e)).mean()
au = ORG["audit"]["horizon_bound_10_90"]
print(f"public trips whose time left is outside [elapsed/9, 9 x elapsed]: {outside:.0%} "
      f"(0 % by construction with the old 10-90 % cut)")
print(f"Takeaway: the horizon bound is gone; the old trick (gain {-au['v2_nll_gain_hgb']:.2f} "
      f"nats for HGB in v2) now costs {au['v3_nll_cost_of_the_same_mask_hgb']:.2f} nats.")

# %% [markdown]
# **The one attack a data split cannot stop: looking the answer up.** The
# test weeks are public AIS data. We tried: the last input point of 300 test
# samples, looked up in the public archive, finds the ship without ambiguity
# in almost every case (cell below), and its future track gives the answer.
# Rounding positions only raises the bar (with a 1 km grid a single point is
# ambiguous, a few points are not), and it would damage the data. So the
# **official final ranking is the time capsule** (`docs/time_capsule.md`,
# competition terms): after the competition closes, the frozen submissions
# are re-run on trips sailed **after** it closed, which no archive held when
# the code was submitted. Submissions that carry answer tables are
# disqualified; the organizers read the code of the top entries. The live
# leaderboard is a practice ranking.

# %%
ra = ORG["audit"]["reidentification"]
u, n = ra["v3_unique_and_correct"]
uc, _ = ra["v3_positions_rounded_1km_unique_and_correct"]
print(f"test samples identified from their last point: {u}/{n} ({u / n:.0%}); "
      f"with positions rounded to 1 km: {uc}/{n}")
print("Takeaway: public data cannot hide the answer of a past trip; the ranking that counts "
      "is scored on trips that did not exist yet.")

# %% [markdown]
# **Adversarial validation.** Can a classifier tell training trips from
# test trips? If it could easily, the test would measure something else
# than the training data teaches.

# %%
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.model_selection import cross_val_predict  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ft = tabular_features(train, classes)
fp = tabular_features(public, classes)
X = pd.concat([ft, fp], ignore_index=True)
y = np.r_[np.zeros(len(ft)), np.ones(len(fp))]
proba = cross_val_predict(HistGradientBoostingClassifier(max_iter=100), X, y, cv=3,
                          method="predict_proba")[:, 1]
auc = roc_auc_score(y, proba)
print(f"train vs public test, ROC AUC = {auc:.3f} (0.5 = indistinguishable)")
print("Takeaway: " + (f"the sets are close (AUC {auc:.2f}): training and test come from "
                      "different months, and the small shift that remains is part of a "
                      "forecasting task."
                      if auc < 0.7 else
                      "there is a clear shift between training and test months; "
                      "robustness to it is part of the task."))

# %% [markdown]
# ## 6. Baselines: the data can answer the question
#
# Six baselines are in `benchmark/solvers/`. Two read only the movement,
# one only the crew, the last two both:
#
# | solver | reads | idea |
# |---|---|---|
# | `Dummy` | nothing | the training frequency of each (destination, bin), the same for everyone |
# | `Crew-only` | crew | believe the crew: P(stop \| typed string) from the training trips, a distribution around the typed ETA |
# | `kNN-wake` | track | "in the wake of others": past ships that were here, heading this way, went... |
# | `GRU-joint` | track | a recurrent network on the track, one softmax over the K x 13 table |
# | `HGB-factorized` (sample submission) | track + crew | gradient boosting for where, and for log(hours) to each candidate destination, with the crew's string and ETA as features; calibrated |
# | `Ensemble` | track + crew | a weighted pool of HGB, GRU and kNN, weights fitted on held-out ships (a stretch goal, not a ceiling) |
#
# The organizers ran them through the platform code (3 ship-grouped folds,
# public and private test sets):

# %%
res = pd.DataFrame(ORG["baselines"]).T
cols = ["nll_cv", "nll_public", "nll_private", "where_public", "when_public",
        "nll_public_A", "nll_public_B", "top1_public", "brier_crew_public",
        "port_mse_private", "train_time"]
res[cols].round(3)

# %%
READS = {"Dummy": "nothing", "Crew-only": "crew", "kNN-wake": "track", "GRU-joint": "track",
         "HGB-factorized": "track + crew", "Ensemble": "track + crew"}
fig, ax = plt.subplots(figsize=(7.5, 3.2))
names = list(res.index)
vals = list(res.nll_public)
order = np.argsort(vals)[::-1]
cols_ = [{"nothing": MUTE, "crew": ORANGE, "track": BLUE, "track + crew": VIOLET}[READS[names[i]]]
         for i in order]
ax.barh([names[i] for i in order], [vals[i] for i in order], color=cols_)
ax.axvline(uni, color=RED, lw=1, ls="--")
ax.text(uni, -0.6, " uniform", color=RED, fontsize=8, va="bottom")
for i, j in enumerate(order):
    ax.text(vals[j] + 0.03, i, f"{vals[j]:.2f}", va="center", fontsize=8, color=INK)
ax.set_xlabel("NLL on the test set, lower is better")
ax.set_title("Baselines (orange: crew only, blue: track only, violet: both)")
plt.show()
best = res.nll_public.min()
print(f"Takeaway: the best baseline gains {res.nll_public['Dummy'] - best:.2f} nats over Dummy, "
      f"and {res.nll_public['Crew-only'] - best:.2f} over believing the crew; "
      "the models that read both the track and the crew lead clearly.")

# %% [markdown]
# **What is each source of information worth?** The same scores, split
# into *where* and *when*, for the best model reading only the crew, only
# the track, and both:

# %%
track_best = res.loc[["kNN-wake", "GRU-joint"], "nll_public"].idxmin()
cmp_ = res.loc[["Crew-only", track_best, "HGB-factorized"],
               ["nll_public", "where_public", "when_public", "top1_public"]].round(3)
cmp_.index = [f"crew only ({'Crew-only'})", f"track only ({track_best})",
              "track + crew (HGB-factorized)"]
c, tk, both = (res.loc[n] for n in ("Crew-only", track_best, "HGB-factorized"))
print("Takeaway: " + (
    "the crew tells *where* better than the track alone"
    if c.where_public < tk.where_public else "the track alone already tells *where* better than the crew")
    + ", " + ("the track tells *when* better than the crew's ETA"
              if tk.when_public < c.when_public else "the crew's ETA tells *when* better")
    + f"; reading both gains {min(c.nll_public, tk.nll_public) - both.nll_public:.2f} nats over "
    "the best single source. The two carry different information: fusing them is the task.")
cmp_

# %% [markdown]
# ### The sample submission, step by step
#
# Train it on the full training set (a few minutes on a laptop) and look at
# what it gets right and wrong.

# %%
from hgb_factorized import FactorizedHGB  # noqa: E402

t0 = time.time()
hgb = FactorizedHGB(meta).fit(train)
P_pub = hgb.predict(public)
print(f"fit + predict in {time.time() - t0:.0f} s; calibration: temperature "
      f"{hgb.T_}, Laplace scale {hgb.sigma_:.2f}, prior weight {hgb.lam_}, "
      f"crew exponent {hgb.beta_}")
print(all_scores(public.samples, P_pub, "public"))

# %%
from crew_only import CrewOnly  # noqa: E402

P_crew = CrewOnly(meta).fit(train).predict(public)
frac = public.samples.elapsed_h / (public.samples.elapsed_h + public.samples.y_hours)
nll_i = per_sample_nll(public.samples.y_port, public.samples.y_hours, P_pub)
nll_d = per_sample_nll(public.samples.y_port, public.samples.y_hours, prior.predict(public))
yk = public.samples.y_port.to_numpy(int)
where_i = -np.log(np.maximum(P_pub.sum(2)[np.arange(len(yk)), yk], P_MIN))
where_d = -np.log(np.maximum(prior.predict(public).sum(2)[np.arange(len(yk)), yk], P_MIN))
Pc_pub = P_crew.sum(2) / P_crew.sum((1, 2))[:, None]
where_c = -np.log(np.maximum(Pc_pub[np.arange(len(yk)), yk], P_MIN))
bins = pd.cut(frac, np.linspace(0, 1, 5))
g = pd.DataFrame({"bin": bins, "HGB": where_i, "Dummy": where_d, "Crew": where_c}
                 ).groupby("bin", observed=True).mean()
fig, ax = plt.subplots(figsize=(7, 3))
mid = [b.mid for b in g.index]
ax.plot(mid, g.Dummy, "o-", color=MUTE, lw=2, label="Dummy")
ax.plot(mid, g.Crew, "o-", color=ORANGE, lw=2, label="Crew-only")
ax.plot(mid, g.HGB, "o-", color=VIOLET, lw=2, label="HGB-factorized (track + crew)")
ax.set_xlabel("progress of the trip at the cut")
ax.set_ylabel("where-NLL (public)")
ax.set_title("Where: the destination as the trip unfolds")
ax.set_ylim(0, None)
ax.legend()
plt.show()
first_last = g.HGB.iloc[0] - g.HGB.iloc[-1]
print("Takeaway: " + (f"the model reads the track: its destination error falls by {first_last:.2f} "
                      "nats from early to late cuts, while the prior learns nothing from progress, "
                      f"and it stays below the crew alone at every stage (gap "
                      f"{(g.Crew - g.HGB).min():.2f} to {(g.Crew - g.HGB).max():.2f} nats)."
                      if first_last > 0 else
                      "the destination error does not fall with progress: the model does not yet "
                      "exploit the track as it unfolds, a clear room for improvement."))

# %% [markdown]
# ## 7. Can the evaluation answer the question?
#
# **Is the test set big enough?** Bootstrap over *ships* (the independent
# unit) of the public set gives a confidence interval for each score and
# for the gap between two models.

# %%
ships = public.samples.ship_id.to_numpy()
uniq, inv = np.unique(ships, return_inverse=True)
rng = np.random.default_rng(0)
boot = []
for _ in range(500):
    w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv]
    boot.append([np.average(nll_d, weights=w), np.average(nll_i, weights=w),
                 np.average(nll_d - nll_i, weights=w)])
boot = np.array(boot)
lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
print(f"Dummy  NLL {nll_d.mean():.3f}  95% CI [{lo[0]:.3f}, {hi[0]:.3f}]")
print(f"HGB    NLL {nll_i.mean():.3f}  95% CI [{lo[1]:.3f}, {hi[1]:.3f}]")
print(f"gap    {(nll_d - nll_i).mean():.3f}  95% CI [{lo[2]:.3f}, {hi[2]:.3f}]")
print(f"Takeaway: the ship-level standard error of a score is about "
      f"{boot[:, 1].std():.3f}: leaderboard gaps above ~{2 * boot[:, 1].std():.2f} are meaningful.")

# %% [markdown]
# **Do public and private agree?** The organizers scored the baselines on
# both sets:

# %%
fig, ax = plt.subplots(figsize=(4.6, 4))
ax.scatter(res.nll_public, res.nll_private, s=60, color=BLUE, zorder=3)
for n, r in res.iterrows():
    ax.annotate(n, (r.nll_public, r.nll_private), xytext=(6, -3), textcoords="offset points",
                fontsize=8)
lim = [min(res.nll_public.min(), res.nll_private.min()) - 0.2,
       max(res.nll_public.max(), res.nll_private.max()) + 0.2]
ax.plot(lim, lim, color=MUTE, lw=1, ls="--")
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_xlabel("NLL public")
ax.set_ylabel("NLL private")
ax.set_title("Public vs private")
plt.show()
same = (res.nll_public.rank() == res.nll_private.rank()).all()
print("Takeaway: " + ("the two test sets rank the baselines the same way; the public column "
                      "is a faithful guide, without revealing the private one." if same else
                      "the two test sets do not rank all baselines the same way: do not "
                      "overfit the public column."))

# %% [markdown]
# **Is the model calibrated?** For the destination, group the predictions
# by the probability given to the top destination, and compare with how
# often it was right.

# %%
Pk = P_pub.sum(2)
conf = Pk.max(1)
hit = Pk.argmax(1) == public.samples.y_port.to_numpy()
qb = pd.qcut(conf, 10, duplicates="drop")
cal = pd.DataFrame({"conf": conf, "hit": hit, "b": qb}).groupby("b", observed=True).mean()
fig, ax = plt.subplots(figsize=(4.6, 4))
ax.plot([0, 1], [0, 1], color=MUTE, ls="--", lw=1)
ax.plot(cal.conf, cal.hit, "o-", color=BLUE, lw=2)
ax.set_xlabel("predicted probability of the top destination")
ax.set_ylabel("observed frequency")
ax.set_title("Calibration (public set)")
plt.show()
gap = np.abs(cal.conf - cal.hit).mean()
print(f"Takeaway: mean gap to the diagonal {gap:.3f}: " + (
    "the model is calibrated, when it says 80 % it is right about 80 % of the time."
    if gap < 0.05 else "the calibration can still be improved, and the NLL rewards it."))

# %% [markdown]
# **Does the model know when the crew is wrong?** A planner does not only
# need the destination: it needs to know *when not to trust* what the ship
# says. For every trip with a known crew string, the model's probability
# that the ship does **not** go where the string points is scored against
# what happened (Brier score, on the leaderboard as `brier_crew`).

# %%
from benchmark_utils.baselines import crew_class  # noqa: E402
from benchmark_utils.metric import crew_brier  # noqa: E402

yc = public.samples.assign(crew_class=crew_class(train.samples, public.samples, K))
known = yc.crew_class >= 0
wrong = (yc.crew_class != yc.y_port)[known].mean()
b_crew, b_hgb = crew_brier(yc, P_crew), crew_brier(yc, P_pub)
print(f"trips with a known crew string: {known.mean():.0%}; the string is wrong for {wrong:.0%} of them")
print(f"Brier (lower is better): believe the crew {b_crew:.3f} | HGB {b_hgb:.3f} | "
      f"constant {wrong * (1 - wrong):.3f}")
print("Takeaway: " + ("reading the track, the model spots a wrong crew string far better than "
                      "the crew-only baseline: overruling the humans is learnable, and measured."
                      if b_hgb < b_crew else "the crew-only baseline knows its own errors best."))

# %% [markdown]
# **The port planner's view.** Calendar snapshots make a second, collective
# question possible: at each snapshot, how many of the ships at sea will
# reach each destination within 24 h? The expected count is the sum of the
# ships' probabilities; the private leaderboard reports its mean squared
# error (`port_mse`). A model can be sharp ship by ship and still biased in
# aggregate.

# %%
pm = res["port_mse_private"].sort_values()
print(pm.round(4).to_string())
print(f"Takeaway: the ranking by port counts ({', '.join(pm.index[:3])} first) "
      + ("matches" if list(pm.index) == list(res.nll_private.sort_values().index) else
         "does not fully match")
      + " the ranking by NLL: the collective forecast is a question of its own.")

# %% [markdown]
# **New ships.** The leaderboard reports the trips of ships never seen in
# training apart (`NLL new ships`). Raw scores of the two groups are not
# comparable (they do not sail the same trips: new ships are more often in
# transit), so we compare each model's **gain over Dummy** in each group:
# a model that relies on knowing the ship gains less on new ships.

# %%
seen_ships = set(train.samples.ship_id)
is_new = ~public.samples.ship_id.isin(seen_ships)
kind_pub = classes.set_index("class_id").kind.reindex(public.samples.y_port).to_numpy()
print(f"trips ending at an exit: known ships {np.mean(kind_pub[~is_new] == 'gate'):.0%}, "
      f"new ships {np.mean(kind_pub[is_new] == 'gate'):.0%}")
gain = pd.DataFrame({
    "gain over Dummy, known ships": res.loc["Dummy", "nll_public_A"] - res.nll_public_A,
    "gain over Dummy, new ships": res.loc["Dummy", "nll_public_B"] - res.nll_public_B,
}).drop(index="Dummy").round(3)
gain["new / known"] = (gain.iloc[:, 1] / gain.iloc[:, 0]).round(2)
print(gain)
worst = gain["new / known"].idxmin()
print(f"Takeaway: every model keeps most of its gain on new ships ({gain['new / known'].min():.0%} "
      f"to {gain['new / known'].max():.0%} of it); {worst} depends most on knowing the ship. "
      "The trajectory, not the ship's identity, carries most of the signal.")

# %% [markdown]
# ## 8. Submit
#
# 1. Copy `benchmark/solvers/hgb_factorized.py` to `my_submission/submission.py`.
# 2. Improve it. Ideas: read the crew's string better (UN/LOCODEs, port
#    names, typos, "A>B" routes: the sample only matches exact strings),
#    learn when to distrust it (a stale ETA, "FOR ORDERS", a string that
#    contradicts the course), use the whole track (the sample uses its last
#    point and 2 hours of speed), the ship's history (`ship_id`), sea
#    routes (a ship in the Great Belt heading north cannot reach the Baltic
#    without turning), weigh training trips by duration to look like the
#    calendar snapshots of the test... and keep it calibrated.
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
