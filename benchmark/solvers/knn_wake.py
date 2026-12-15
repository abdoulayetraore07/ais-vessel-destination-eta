"""Baseline: "in the wake of others" (nearest neighbours on past tracks).

Every point of every training track is a piece of evidence: a ship that
was *here*, sailing *this way*, ended up at destination k after t more
hours. For a new sample, the K nearest such points (position in km, plus
the heading scaled to ``HEADING_KM`` km) vote; each vote spreads over the
time bins as a Laplace distribution around log(t). Votes of one trip are
shared (a trip leaves many points close to each other), and the vote is
mixed with the training prior. The number of neighbours, the time spread
and the mixing weight are fitted on 20 % of the training ships.

No learning in the usual sense: a strong, transparent reference.
"""

import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KDTree

from benchmark_utils.base_solver import CompetSolver
from benchmark_utils.baselines import Prior, bin_probs_lognormal
from benchmark_utils.metric import N_BINS, P_MIN, time_bin

HEADING_KM = 15.0
KM_LAT, KM_LON = 111.2, 111.2 * np.cos(np.radians(56))


def _embed(lat, lon, cog, sog):
    c = np.radians(np.nan_to_num(cog))
    moving = (np.nan_to_num(sog) > 1.0).astype(float)
    return np.column_stack(
        [
            lat * KM_LAT,
            lon * KM_LON,
            HEADING_KM * moving * np.cos(c),
            HEADING_KM * moving * np.sin(c),
        ]
    )


class WakeKNN:

    def __init__(self, meta, seed=0, max_ref=1_500_000):
        self.K = len(meta["classes"])
        self.meta = meta
        self.seed = seed
        self.max_ref = max_ref

    def _reference(self, train):
        p = train.points.merge(
            train.samples[["sample_id", "y_port", "y_hours"]], on="sample_id"
        )
        p = p[p["sog"] > 0.5]  # moving points only
        if len(p) > self.max_ref:
            p = p.sample(self.max_ref, random_state=self.seed)
        trip = p["sample_id"].astype("category").cat.codes.to_numpy()
        return dict(
            tree=KDTree(
                _embed(
                    p["lat"].to_numpy(),
                    p["lon"].to_numpy(),
                    p["cog"].to_numpy(),
                    p["sog"].to_numpy(),
                )
            ),
            k=p["y_port"].to_numpy(int),
            logt=np.log(
                np.maximum(
                    p["y_hours"].to_numpy() - p["dt_h"].to_numpy(), 0.05
                )
            ),
            trip=trip,
        )

    def _votes(self, ref, data, n_nb):
        last = data.last_point()
        q = _embed(
            last["lat"].to_numpy(),
            last["lon"].to_numpy(),
            last["cog"].to_numpy(),
            last["sog"].to_numpy(),
        )
        d, idx = ref["tree"].query(q, k=n_nb)
        trip = ref["trip"][idx]
        # one vote per trip: weight 1 / (number of its points among the nb)
        w = np.empty_like(d)
        for i in range(len(q)):
            _, inv, cnt = np.unique(
                trip[i], return_inverse=True, return_counts=True
            )
            w[i] = 1.0 / cnt[inv]
        w *= 1.0 / (1.0 + d / 5.0)  # closer counts more
        return ref["k"][idx], ref["logt"][idx], w

    def _table(self, votes, sigma, lam):
        k, logt, w = votes
        n, m = k.shape
        T = bin_probs_lognormal(logt, sigma)  # (n, m, B)
        P = np.zeros((n, self.K, N_BINS))
        rows = np.repeat(np.arange(n), m)
        np.add.at(
            P, (rows, k.ravel()), (w[..., None] * T).reshape(n * m, N_BINS)
        )
        P /= P.sum(axis=(1, 2), keepdims=True)
        return (1 - lam) * P + lam * self.prior.P_[None]

    def fit(self, train):
        s = train.samples
        self.prior = Prior(self.meta).fit(train)
        tr, ca = next(
            GroupShuffleSplit(1, test_size=0.2, random_state=self.seed).split(
                s, groups=s["ship_id"]
            )
        )
        ref = self._reference(train.subset(tr))
        cal = train.subset(ca)
        yk = cal.samples["y_port"].to_numpy(int)
        yb = time_bin(cal.samples["y_hours"])
        best = (np.inf, None)
        for n_nb in (20, 50, 100):
            votes = self._votes(ref, cal, n_nb)
            for sigma in (0.2, 0.35, 0.5):
                for lam in (0.02, 0.05, 0.1, 0.2):
                    P = self._table(votes, sigma, lam)
                    nll = -np.log(
                        np.maximum(P[np.arange(len(yk)), yk, yb], P_MIN)
                    ).mean()
                    if nll < best[0]:
                        best = (nll, (n_nb, sigma, lam))
        self.n_nb_, self.sigma_, self.lam_ = best[1]
        self.ref_ = self._reference(train)
        return self

    def predict(self, data):
        return self._table(
            self._votes(self.ref_, data, self.n_nb_), self.sigma_, self.lam_
        )


class Solver(CompetSolver):
    name = "kNN-wake"

    def get_model(self, meta):
        return WakeKNN(meta)
