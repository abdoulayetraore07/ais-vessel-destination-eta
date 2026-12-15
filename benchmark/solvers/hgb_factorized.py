"""Sample submission: gradient boosting, factorized as where x when.

    P(k, b | x) = P(k | x) * P(b | k, x)

- where: a gradient-boosted classifier over the K destinations, on simple
  features of the last report, the ship and the trip, plus the distance and
  heading alignment to every destination;
- when: a gradient-boosted regressor of log(hours left), trained with the
  features of the true destination and queried for every candidate k; its
  error is modelled as a Laplace distribution on the log scale, which turns
  a point ETA into probabilities over the 13 time bins;
- calibration: on 20 % of the training ships held out, a temperature for
  the destination probabilities, the Laplace scale, and a mixing weight
  with the training prior are fitted to minimise the NLL (the models are
  not refitted on all the data, to stay well within the time limit: set
  ``refit=True`` to trade time for a little accuracy). Boosted trees are
  over-confident on ships they have never seen; this step is what lets the
  model beat the prior on new ships too.
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier as HGBC
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR
from sklearn.model_selection import GroupShuffleSplit

from benchmark_utils.base_solver import CompetSolver
from benchmark_utils.baselines import Prior, bin_probs_lognormal, temper
from benchmark_utils.data import tabular_features
from benchmark_utils.metric import P_MIN, time_bin

CAT = ["src_class", "ship_type", "nav"]


class FactorizedHGB:

    def __init__(self, meta, max_iter=150, seed=0, refit=False):
        self.classes = meta["classes"]
        self.meta = meta
        self.K = len(self.classes)
        self.max_iter = max_iter
        self.refit = refit
        self.seed = seed
        self.coords = self.classes["lat"].notna().to_numpy()

    # ---- features ------------------------------------------------------
    def _x(self, data):
        f = tabular_features(data, self.classes)
        return f

    def _per_k(self, f):
        """Stack (n*K) rows: shared features + those of candidate k."""
        n = len(f)
        base = f[[c for c in f if not c.startswith(("d_", "a_"))]]
        rows = base.loc[base.index.repeat(self.K)].reset_index(drop=True)
        k = np.tile(np.arange(self.K), n)
        d = np.full((n, self.K), np.nan)
        a = np.full((n, self.K), np.nan)
        for j in np.flatnonzero(self.coords):
            d[:, j] = f[f"d_{j}"].to_numpy()
            a[:, j] = f[f"a_{j}"].to_numpy()
        rows["k"] = k
        rows["d_k"] = d.ravel()
        rows["a_k"] = a.ravel()
        rows["eta_naive"] = np.log1p(
            rows["d_k"] / 1.852 / np.maximum(rows["sog_2h"], 1.0)
        )
        return rows

    def _cat_mask(self, cols):
        return [c in CAT + ["k"] for c in cols]

    # ---- fit -------------------------------------------------------------
    def _fit_models(self, f, y):
        where = HGBC(
            max_iter=self.max_iter,
            learning_rate=0.1,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            categorical_features=self._cat_mask(f.columns),
            early_stopping=True,
            validation_fraction=0.1,
            random_state=self.seed,
        )
        where.fit(f, y["y_port"])
        rows = self._per_k(f)
        true = np.arange(len(f)) * self.K + y["y_port"].to_numpy(int)
        Xt = rows.iloc[true].reset_index(drop=True)
        when = HGBR(
            max_iter=self.max_iter,
            learning_rate=0.1,
            loss="absolute_error",
            categorical_features=self._cat_mask(Xt.columns),
            early_stopping=True,
            validation_fraction=0.1,
            random_state=self.seed,
        )
        when.fit(Xt, np.log(np.maximum(y["y_hours"].to_numpy(), 1e-2)))
        return where, when

    def _raw(self, where, when, f):
        Pk = np.zeros((len(f), self.K))
        Pk[:, where.classes_.astype(int)] = where.predict_proba(f)
        mu = when.predict(self._per_k(f)).reshape(len(f), self.K)
        return Pk, mu

    def _combine(self, Pk, mu, T, sigma, lam):
        Pk = temper(np.maximum(Pk, 1e-9), T)
        P = Pk[:, :, None] * bin_probs_lognormal(mu, sigma)
        return (1 - lam) * P + lam * self.prior.P_[None]

    def fit(self, train):
        s = train.samples.reset_index(drop=True)
        f = self._x(train)
        self.prior = Prior(self.meta).fit(train)
        tr, ca = next(
            GroupShuffleSplit(1, test_size=0.2, random_state=self.seed).split(
                s, groups=s["ship_id"]
            )
        )
        where, when = self._fit_models(
            f.iloc[tr].reset_index(drop=True),
            s.iloc[tr].reset_index(drop=True),
        )
        Pk, mu = self._raw(where, when, f.iloc[ca].reset_index(drop=True))
        yk = s["y_port"].to_numpy(int)[ca]
        yb = time_bin(s["y_hours"].to_numpy()[ca])
        res = (
            np.log(np.maximum(s["y_hours"].to_numpy()[ca], 1e-2))
            - mu[np.arange(len(ca)), yk]
        )
        sigma = max(np.mean(np.abs(res)), 0.05)  # Laplace MLE
        best = (np.inf, None)
        for T in (0.8, 1.0, 1.25, 1.5, 2.0, 2.5):
            for lam in (0.01, 0.03, 0.1, 0.2, 0.35):
                for sm in (0.8, 1.0, 1.25):
                    P = self._combine(Pk, mu, T, sigma * sm, lam)
                    nll = -np.log(
                        np.maximum(P[np.arange(len(ca)), yk, yb], P_MIN)
                    ).mean()
                    if nll < best[0]:
                        best = (nll, (T, sigma * sm, lam))
        self.T_, self.sigma_, self.lam_ = best[1]
        if self.refit:  # all the data, calibrated settings: 2x the time
            self.where_, self.when_ = self._fit_models(f, s)
        else:
            self.where_, self.when_ = where, when
        return self

    def predict(self, data):
        Pk, mu = self._raw(self.where_, self.when_, self._x(data))
        return self._combine(Pk, mu, self.T_, self.sigma_, self.lam_)


class Solver(CompetSolver):
    name = "HGB-factorized"

    def get_model(self, meta):
        return FactorizedHGB(meta)
