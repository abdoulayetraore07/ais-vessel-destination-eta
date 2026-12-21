"""The competition metric: one source of truth for the objective and the
scoring program (``tools/create_bundle.py`` ships ``benchmark_utils`` with
the scoring program).

A prediction is a joint probability table ``P`` of shape
``(n_samples, n_classes, n_time_bins)``: ``P[i, k, b]`` is the probability
that ship ``i`` arrives at destination ``k`` (a port, or an exit of the
covered area) with a remaining time in bin ``b`` of ``TIME_EDGES`` (hours).

The score is the mean negative log-likelihood of the observed
(destination, time bin) pair, lower is better::

    NLL_i = -log max(P[i, k_i, b_i], P_MIN)

It is a strictly proper scoring rule: the expected score is minimal only
for the true distribution, so a model gains nothing by being over- or
under-confident. It splits exactly into a "where" and a "when" part,

    -log P(k, b) = -log P(k)  -  log P(b | k),

which the leaderboard also reports. ``P_MIN`` caps the cost of a single
confident mistake at -log(1e-6) = 13.8 nats, about twice the score of a
uniform guess over the 82 x 13 cells (log 1066 = 7.0), so that a handful
of samples cannot decide the ranking.
"""

import numpy as np

NAME = "nll"
# Remaining time to arrival, in hours: 13 bins, finer where decisions are
# made (the last hours before arrival), coarser beyond two days.
TIME_EDGES = np.array([0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 36, 48, 72, np.inf])
N_BINS = len(TIME_EDGES) - 1
P_MIN = 1e-6


def time_bin(hours):
    """Index of the time bin of each remaining time (hours)."""
    hours = np.asarray(hours, dtype=float)
    b = np.searchsorted(TIME_EDGES, hours, side="right") - 1
    return np.clip(b, 0, N_BINS - 1)


def check_proba(P, n_samples, n_classes):
    """Validate a prediction and renormalize it; fail loudly otherwise."""
    P = np.asarray(P, dtype=np.float64)
    expected = (n_samples, n_classes, N_BINS)
    if P.shape != expected:
        raise ValueError(f"prediction shape {P.shape}, expected {expected}")
    if not np.isfinite(P).all() or (P < 0).any():
        raise ValueError("prediction has negative or non-finite values")
    s = P.sum(axis=(1, 2), keepdims=True)
    if (s <= 0).any():
        raise ValueError("a prediction sums to 0")
    return P / s


def per_sample_nll(y_port, y_hours, P):
    y_port = np.asarray(y_port, dtype=int)
    P = check_proba(P, len(y_port), P.shape[1])
    p = P[np.arange(len(y_port)), y_port, time_bin(y_hours)]
    return -np.log(np.maximum(p, P_MIN))


def _wmean(x, w):
    return float(np.mean(x) if w is None else np.average(x, weights=w))


def score(y_true, P, w=None):
    """Mean joint NLL; ``y_true`` has ``y_port`` and ``y_hours`` columns."""
    return _wmean(per_sample_nll(y_true["y_port"], y_true["y_hours"], P), w)


def where_nll(y_true, P, w=None):
    """NLL of the destination alone (the marginal of P over time)."""
    y = np.asarray(y_true["y_port"], dtype=int)
    P = check_proba(P, len(y), P.shape[1])
    pk = P.sum(axis=2)[np.arange(len(y)), y]
    return _wmean(-np.log(np.maximum(pk, P_MIN)), w)


def when_nll(y_true, P, w=None):
    """NLL of the time bin given the true destination (score - where)."""
    return score(y_true, P, w) - where_nll(y_true, P, w)


def top1_accuracy(y_true, P, w=None):
    y = np.asarray(y_true["y_port"], dtype=int)
    return _wmean(P.sum(axis=2).argmax(axis=1) == y, w)


def crew_brier(y_true, P):
    """Does the model know when the crew is wrong? ``crew_class`` is the
    destination the crew's typed string points to (-1: unknown string).
    For each sample with a known string, the model's probability that the
    ship does NOT go there, ``q = 1 - P(crew_class)``, is scored against
    what happened with the Brier score (a proper score, lower is better)."""
    c = np.asarray(y_true["crew_class"], dtype=int)
    y = np.asarray(y_true["y_port"], dtype=int)
    m = c >= 0
    P = check_proba(P, len(y), P.shape[1])
    q = 1 - P.sum(axis=2)[np.arange(len(y)), np.maximum(c, 0)]
    return float(np.mean((q[m] - (y[m] != c[m])) ** 2))


def port_count_mse(y_true, P, horizon_h=24):
    """The port planner's view: at each calendar snapshot (``snap``), the
    expected number of the snapshot's ships arriving at each destination
    within ``horizon_h`` hours is the sum of their probabilities. Mean
    squared error against the observed counts, over snapshots and
    destinations (the MSE is minimized by the true expected count)."""
    y = np.asarray(y_true["y_port"], dtype=int)
    b = time_bin(y_true["y_hours"])
    P = check_proba(P, len(y), P.shape[1])
    nb = int(np.searchsorted(TIME_EDGES, horizon_h))  # bins below horizon
    p = P[:, :, :nb].sum(axis=2)
    o = np.zeros_like(p)
    hit = b < nb
    o[np.flatnonzero(hit), y[hit]] = 1.0
    snap = np.asarray(y_true["snap"])
    _, g = np.unique(snap, return_inverse=True)
    E = np.zeros((g.max() + 1, p.shape[1]))
    Obs = np.zeros_like(E)
    np.add.at(E, g, p)
    np.add.at(Obs, g, o)
    return float(np.mean((E - Obs) ** 2))


def all_scores(y_true, P, prefix, w=None):
    """Every leaderboard number for one evaluation set; ``w``: optional
    sample weights (the CV weighs train trips like snapshots do)."""
    res = {
        f"{NAME}_{prefix}": score(y_true, P, w),
        f"where_{prefix}": where_nll(y_true, P, w),
        f"when_{prefix}": when_nll(y_true, P, w),
        f"top1_{prefix}": top1_accuracy(y_true, P, w),
    }
    if "crew_class" in y_true:
        res[f"brier_crew_{prefix}"] = crew_brier(y_true, P)
    if "snap" in y_true:
        res[f"port_mse_{prefix}"] = port_count_mse(y_true, P)
    return res
