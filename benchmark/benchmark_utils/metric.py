"""The competition metrics: one source of truth for the objective and the
scoring program (``tools/create_bundle.py`` ships ``benchmark_utils`` with
the scoring program).

Main task: Sea-Lane. For each ship, ``M = 25`` scenarios of its future
positions, an array ``X`` of shape ``(n, 25, 6, 2)``: scenario ``m`` puts the
ship at ``X[i, m, j] = (x, y)`` (km, the frame of the ``x_km`` / ``y_km``
columns) ``HORIZONS_H[j]`` hours after the cut. After its arrival (a berth,
or the exit of the covered area) a ship stays at its arrival point.

The score is the empirical **energy score** of the 25 scenarios against the
observed positions ``y`` (lower is better)::

    ES_i = 1/M sum_m ||X_m - y||  -  1/(2 M^2) sum_m sum_m' ||X_m - X_m'||

over the 12 coordinates, each horizon divided by ``SCALE_KM[j]``, the RMS
distance travelled by the training ships in ``HORIZONS_H[j]`` hours (the
error of a "the ship stays still" forecast). It is a strictly proper score
for the distribution of the 25 points (Gneiting and Raftery, 2007): no
over- or under-dispersion pays, and scenarios that keep the dependence
between horizons (real tracks) score better than independent clouds. The
``1/(2 M^2)`` form (not ``1/(2 M (M-1))``) keeps it proper when the
scenarios are chosen, not drawn.

Why the scale: without it, +16 h and +24 h carry 77 % of the squared norm
(measured on a training block, rule fixed before looking at the rankings);
with it, each horizon carries 16 to 18 %. The unscaled energy score in km
(``es_km``), the score per horizon and the short / long horizons are
reported too.

A label framed by a reception gap of more than 2 h is left out of the norm
(``pos_ok_*`` False); the score of a ship with ``k`` labels left is then
scaled by ``sqrt(6 / k)``. The mask depends on the data only, not on the
forecast, so the score stays proper.

Secondary task (optional): the joint table of the next stop x time to
arrival, ``P`` of shape ``(n, K, 13)``, scored by its negative
log-likelihood (``nll``) as in v3.
"""

import numpy as np

NAME = "es"
M_SCENARIOS = 25
HORIZONS_H = np.array([1, 2, 4, 8, 16, 24])
# RMS distance (km) between the cut position and the position HORIZONS_H
# later, over the training ships (labels kept): the "static" error.
SCALE_KM = np.array([21.0, 38.0, 68.0, 116.0, 172.0, 199.0])
# Every coordinate of a forecast must lie within this distance of the
# origin of the km frame (the covered area spans about 900 km).
BOX_KM = 1500.0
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


def port_scores(y_true, P, prefix, w=None):
    """Every leaderboard number for one evaluation set; ``w``: optional
    sample weights (the CV weighs train trips like snapshots do)."""
    res = {
        f"nll_{prefix}": score(y_true, P, w),
        f"where_{prefix}": where_nll(y_true, P, w),
        f"when_{prefix}": when_nll(y_true, P, w),
        f"top1_{prefix}": top1_accuracy(y_true, P, w),
    }
    if "crew_class" in y_true:
        res[f"brier_crew_{prefix}"] = crew_brier(y_true, P)
    if "snap" in y_true:
        res[f"port_mse_{prefix}"] = port_count_mse(y_true, P)
    return res


# ---------------------------------------------------------------------------
# Sea-Lane: scenarios of future positions
# ---------------------------------------------------------------------------
def positions(samples):
    """Observed positions ``(n, 6, 2)`` (km) and their mask ``(n, 6)``."""
    h = HORIZONS_H
    Y = np.stack([samples[[f"pos_x_{k}h", f"pos_y_{k}h"]].to_numpy(float)
                  for k in h], axis=1)
    ok = np.stack([samples[f"pos_ok_{k}h"].to_numpy(bool) for k in h],
                  axis=1)
    return Y, ok


def check_paths(X, n_samples):
    """Validate a scenario forecast; fail loudly otherwise."""
    X = np.asarray(X, dtype=np.float64)
    expected = (n_samples, M_SCENARIOS, len(HORIZONS_H), 2)
    if X.shape != expected:
        raise ValueError(f"prediction shape {X.shape}, expected {expected}")
    if not np.isfinite(X).all():
        raise ValueError("prediction has non-finite values")
    if np.abs(X).max() > BOX_KM:
        raise ValueError(f"a coordinate lies more than {BOX_KM} km from "
                         "the origin of the km frame")
    return X


def energy_score(Y, X, ok=None, scale=SCALE_KM):
    """Per-sample energy score; ``scale`` None gives kilometres."""
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    n, M, H = X.shape[:3]
    s = np.ones(H) if scale is None else np.asarray(scale, float)
    X = X / s[None, None, :, None]
    Y = Y / s[None, :, None]
    if ok is not None:
        X = X * ok[:, None, :, None]
        Y = Y * ok[:, :, None]
    X = X.reshape(n, M, -1)
    Y = Y.reshape(n, -1)
    t1 = np.linalg.norm(X - Y[:, None], axis=2).mean(1)
    t2 = np.zeros(n)
    for m in range(M):
        t2 += np.linalg.norm(X - X[:, m:m + 1], axis=2).sum(1)
    es = t1 - t2 / (2 * M * M)
    if ok is not None:
        es = es * np.sqrt(H / np.maximum(ok.sum(1), 1))
    return es


def variogram_score(Y, X, ok=None, p=0.5):
    """Variogram score of order ``p`` (Scheuerer and Hamill, 2015) over
    the pairs of horizons, x and y apart, in km: it checks that the
    scenarios move like the ships between horizons. Diagnostic only."""
    s = np.zeros(len(Y))
    ok = np.ones(Y.shape[:2], bool) if ok is None else ok
    for a in range(Y.shape[1]):
        for b in range(a + 1, Y.shape[1]):
            m = ok[:, a] & ok[:, b]
            for k in range(2):
                ey = np.abs(Y[:, a, k] - Y[:, b, k]) ** p
                ex = (np.abs(X[:, :, a, k] - X[:, :, b, k]) ** p).mean(1)
                s += m * (ey - ex) ** 2
    return s


def central_coverage(Y, X, ok=None, level=0.8, seed=0):
    """Share of observed positions inside the central ``level`` region of
    the 25 scenarios, per horizon: rank the 26 points (scenarios and
    truth) by their mean distance to the others (the most central first);
    the truth is inside if its rank is within the first ``level``. 0.8 for
    a calibrated forecast; above, too dispersed; below, overconfident."""
    rng = np.random.default_rng(seed)
    out = []
    for j in range(Y.shape[1]):
        P = np.concatenate([X[:, :, j], Y[:, None, j]], 1)
        D = np.linalg.norm(P[:, :, None] - P[:, None], axis=3).mean(2)
        below = (D[:, :-1] < D[:, -1:]).sum(1)
        ties = (D[:, :-1] == D[:, -1:]).sum(1)
        r = (below + rng.random(len(Y)) * (ties + 1)) / (X.shape[1] + 1)
        m = np.ones(len(Y), bool) if ok is None else ok[:, j]
        out.append(float((r[m] <= level).mean()))
    return np.array(out)


def _avg(x, w):
    return float(np.mean(x) if w is None else np.average(x, weights=w))


def track_scores(samples, X, prefix, w=None):
    """Every Sea-Lane number for one evaluation set."""
    Y, ok = positions(samples)
    X = check_paths(X, len(Y))
    res = {f"{NAME}_{prefix}": _avg(energy_score(Y, X, ok), w),
           f"es_km_{prefix}": _avg(energy_score(Y, X, ok, None), w)}
    short, long_ = slice(0, 3), slice(3, 6)
    res[f"es_short_{prefix}"] = _avg(energy_score(
        Y[:, short], X[:, :, short], ok[:, short], SCALE_KM[short]), w)
    res[f"es_long_{prefix}"] = _avg(energy_score(
        Y[:, long_], X[:, :, long_], ok[:, long_], SCALE_KM[long_]), w)
    for j, h in enumerate(HORIZONS_H):
        m = ok[:, j]
        e = energy_score(Y[m][:, [j]], X[m][:, :, [j]], None, None)
        res[f"es_km_{h}h_{prefix}"] = _avg(e, None if w is None else w[m])
    res[f"vs_{prefix}"] = _avg(variogram_score(Y, X, ok), w)
    res[f"cover80_{prefix}"] = float(central_coverage(Y, X, ok).mean())
    return res
