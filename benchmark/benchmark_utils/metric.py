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


def score(y_true, P):
    """Mean joint NLL; ``y_true`` has ``y_port`` and ``y_hours`` columns."""
    return float(per_sample_nll(y_true["y_port"], y_true["y_hours"], P).mean())


def where_nll(y_true, P):
    """NLL of the destination alone (the marginal of P over time)."""
    y = np.asarray(y_true["y_port"], dtype=int)
    P = check_proba(P, len(y), P.shape[1])
    pk = P.sum(axis=2)[np.arange(len(y)), y]
    return float(-np.log(np.maximum(pk, P_MIN)).mean())


def when_nll(y_true, P):
    """NLL of the time bin given the true destination (score - where)."""
    return score(y_true, P) - where_nll(y_true, P)


def top1_accuracy(y_true, P):
    y = np.asarray(y_true["y_port"], dtype=int)
    return float((P.sum(axis=2).argmax(axis=1) == y).mean())


def all_scores(y_true, P, prefix):
    """Every leaderboard number for one evaluation set."""
    return {
        f"{NAME}_{prefix}": score(y_true, P),
        f"where_{prefix}": where_nll(y_true, P),
        f"when_{prefix}": when_nll(y_true, P),
        f"top1_{prefix}": top1_accuracy(y_true, P),
    }
