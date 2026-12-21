"""B2, a strong point forecast: 12 gradient-boosted regressors, one per
horizon and coordinate, of the displacement from the cut position (on the
v3 features, crew strings included). One path, repeated 25 times: the
energy score then reduces to the mean distance, and the model pays for
having no spread (several plausible routes average into a route that no
ship takes)."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR

from benchmark_utils.base_solver import CompetSolver
from benchmark_utils.baselines import CrewEncoder
from benchmark_utils.data import tabular_features
from benchmark_utils.metric import positions
from benchmark_utils.tracks import last_state, repeat_paths


class HGBTracks:

    def __init__(self, meta, max_iter=300, seed=0):
        self.meta, self.max_iter, self.seed = meta, max_iter, seed
        self.K = len(meta["classes"])

    def _x(self, data, fit=False):
        f = tabular_features(data, self.meta["classes"])
        X0, _, _ = last_state(data)
        f["x_km"], f["y_km"] = X0[:, 0], X0[:, 1]
        if "crew_dest" in data.samples:
            if fit:
                self.crew_ = CrewEncoder(self.K)
                P, n = self.crew_.fit_transform(data.samples)
            else:
                P, n = self.crew_.transform(data.samples)
            f["crew_top"] = np.where(n > 0, P.argmax(1), -1)
            f["crew_top_p"] = np.where(n > 0, P.max(1), np.nan)
        return f, X0

    def fit(self, train):
        f, X0 = self._x(train, fit=True)
        Y, ok = positions(train.samples)
        cat = [c in ("src_class", "ship_type", "nav", "crew_top")
               for c in f.columns]
        self.models_ = {}
        for j in range(Y.shape[1]):
            for k in range(2):
                m = ok[:, j]
                r = HGBR(max_iter=self.max_iter, learning_rate=0.08,
                         categorical_features=cat, random_state=self.seed)
                r.fit(f[m], Y[m, j, k] - X0[m, k])
                self.models_[j, k] = r
        return self

    def predict(self, data):
        f, X0 = self._x(data)
        P = np.zeros((len(f), 6, 2))
        for (j, k), r in self.models_.items():
            P[:, j, k] = X0[:, k] + r.predict(f)
        return repeat_paths(P)


class Solver(CompetSolver):
    name = "B2-hgb-point"

    def get_model(self, meta):
        return HGBTracks(meta)
