"""Sample submission: gradient boosting, factorized as where x when.

    P(k, b | x) = P(k | x) * P(b | k, x)

- where: a gradient-boosted classifier over the K destinations, on simple
  features of the last report, the ship and the trip, plus the distance and
  heading alignment to every destination;
- when: a gradient-boosted regressor of log(hours left), trained with the
  features of the true destination and queried for every candidate k; its
  error is modelled as a Laplace distribution on the log scale, which turns
  a point ETA into probabilities over the 13 time bins;
- the crew: what the crew typed (destination string, ETA) enters as
  features: the most likely destination given the string and its
  probability (:class:`CrewEncoder`, out of fold on the training rows), the
  probability of each candidate k for the time model, and the crew ETA; the
  string's ``P(k | string)`` is also multiplied in, with a fitted exponent
  ``beta`` (a product of experts);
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
from benchmark_utils.baselines import (
    CrewEncoder, Prior, bin_probs_lognormal, temper)
from benchmark_utils.data import tabular_features
from benchmark_utils.metric import P_MIN, time_bin

CAT = ["src_class", "ship_type", "nav", "crew_top"]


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
    def _x(self, data, crew=None):
        f = tabular_features(data, self.classes)
        if crew is not None:
            Pc, n = crew
            o = np.argsort(-Pc, axis=1)
            r = np.arange(len(f))
            known = n > 0
            f["crew_top"] = np.where(known, o[:, 0], -1)
            f["crew_top_p"] = np.where(known, Pc[r, o[:, 0]], np.nan)
            f["crew_top2_p"] = np.where(known, Pc[r, o[:, 1]], np.nan)
            f["crew_n"] = np.log1p(n)
            self._pc = Pc  # for the per-candidate features
        else:
            self._pc = None
        return f

    def _crew(self, data):
        if "crew_dest" not in data.samples:
            return None
        return self.crew_enc_.transform(data.samples)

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
        if self._pc is not None:
            rows["crew_p_k"] = self._pc.ravel()
        return rows

    def _cat_mask(self, cols):
        return [c in CAT + ["k"] for c in cols]

    # ---- fit -------------------------------------------------------------
    def _fit_models(self, f, y, pc=None):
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
        self._pc = pc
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

    def _raw(self, where, when, f, pc=None):
        Pk = np.zeros((len(f), self.K))
        Pk[:, where.classes_.astype(int)] = where.predict_proba(f)
        self._pc = pc
        mu = when.predict(self._per_k(f)).reshape(len(f), self.K)
        return Pk, mu

    def _combine(self, Pk, mu, T, sigma, lam, beta=0.0, pc=None):
        L = np.log(np.maximum(Pk, 1e-9))
        if beta and pc is not None:
            L = L + beta * np.log(np.maximum(pc, 1e-9))
        Pk = temper(np.exp(L - L.max(1, keepdims=True)), T)
        P = Pk[:, :, None] * bin_probs_lognormal(mu, sigma)
        return (1 - lam) * P + lam * self.prior.P_[None]

    def fit(self, train):
        s = train.samples.reset_index(drop=True)
        pc_all = None
        if "crew_dest" in s:
            self.crew_enc_ = CrewEncoder(self.K)
            pc_all = self.crew_enc_.fit_transform(s)
        f = self._x(train, pc_all)
        pc = None if pc_all is None else pc_all[0]
        self.prior = Prior(self.meta).fit(train)
        tr, ca = next(
            GroupShuffleSplit(1, test_size=0.2, random_state=self.seed).split(
                s, groups=s["ship_id"]
            )
        )
        sub = (lambda i: None) if pc is None else (lambda i: pc[i])
        where, when = self._fit_models(
            f.iloc[tr].reset_index(drop=True),
            s.iloc[tr].reset_index(drop=True),
            sub(tr),
        )
        Pk, mu = self._raw(
            where, when, f.iloc[ca].reset_index(drop=True), sub(ca)
        )
        yk = s["y_port"].to_numpy(int)[ca]
        yb = time_bin(s["y_hours"].to_numpy()[ca])
        res = (
            np.log(np.maximum(s["y_hours"].to_numpy()[ca], 1e-2))
            - mu[np.arange(len(ca)), yk]
        )
        sigma = max(np.mean(np.abs(res)), 0.05)  # Laplace MLE
        best = (np.inf, None)
        betas = (0.0,) if pc is None else (0.0, 0.25, 0.5, 0.75, 1.0)
        r = np.arange(len(ca))
        prior = self.prior.P_[yk, yb]
        Lk = np.log(np.maximum(Pk, 1e-9))
        Lc = None if pc is None else np.log(np.maximum(sub(ca), 1e-9))
        # the score only needs P at the true (k, b): no full tables here
        tb = {sm: bin_probs_lognormal(mu[r, yk], sigma * sm)[r, yb]
              for sm in (0.8, 1.0, 1.25)}
        for beta in betas:
            L = Lk if not beta else Lk + beta * Lc
            for T in (0.8, 1.0, 1.25, 1.5, 2.0, 2.5):
                pk = temper(np.exp(L - L.max(1, keepdims=True)), T)[r, yk]
                for sm, pb in tb.items():
                    for lam in (0.01, 0.03, 0.1, 0.2, 0.35):
                        p = (1 - lam) * pk * pb + lam * prior
                        nll = -np.log(np.maximum(p, P_MIN)).mean()
                        if nll < best[0]:
                            best = (nll, (T, sigma * sm, lam, beta))
        self.T_, self.sigma_, self.lam_, self.beta_ = best[1]
        if self.refit:  # all the data, calibrated settings: 2x the time
            self.where_, self.when_ = self._fit_models(f, s, pc)
        else:
            self.where_, self.when_ = where, when
        return self

    def predict(self, data):
        crew = self._crew(data)
        pc = None if crew is None else crew[0]
        Pk, mu = self._raw(self.where_, self.when_, self._x(data, crew), pc)
        return self._combine(Pk, mu, self.T_, self.sigma_, self.lam_,
                             self.beta_, pc)


class Solver(CompetSolver):
    name = "HGB-factorized"

    def get_model(self, meta):
        return FactorizedHGB(meta)
