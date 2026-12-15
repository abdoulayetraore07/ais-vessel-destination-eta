"""Stretch baseline: a weighted pool of the three learned baselines.

    P = w1 * P_hgb + w2 * P_gru + w3 * P_knn

The three models train on 85 % of the training ships; the weights are
fitted on the other 15 % to minimise the NLL (a linear pool of calibrated
forecasts is itself calibrated, and the log score rewards combining models
that err differently). It shows how much is left on the table by any
single family of model; it is not the ceiling.
"""

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from benchmark_utils.base_solver import CompetSolver
from benchmark_utils.metric import P_MIN, time_bin


def _load(name):
    """The sibling baselines are single files, not a package: load by path."""
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_ais_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Pool:

    def __init__(self, meta, seed=0):
        self.meta, self.seed = meta, seed

    def fit(self, train):
        s = train.samples
        tr, ho = next(
            GroupShuffleSplit(1, test_size=0.15, random_state=self.seed)
            .split(s, groups=s["ship_id"]))
        fit_set, hold = train.subset(tr), train.subset(ho)
        hgb = _load("hgb_factorized").FactorizedHGB
        gru = _load("gru_joint").JointGRU
        knn = _load("knn_wake").WakeKNN
        self.models_ = [hgb(self.meta).fit(fit_set),
                        gru(self.meta, time_budget_s=420).fit(fit_set),
                        knn(self.meta).fit(fit_set)]
        Ps = [m.predict(hold) for m in self.models_]
        yk = hold.samples["y_port"].to_numpy(int)
        yb = time_bin(hold.samples["y_hours"])
        p = np.stack([P[np.arange(len(yk)), yk, yb] for P in Ps], 1)
        best = (np.inf, None)
        grid = np.linspace(0, 1, 11)
        for a in grid:
            for b in grid:
                if a + b > 1 + 1e-9:
                    continue
                w = np.array([a, b, 1 - a - b])
                nll = -np.log(np.maximum(p @ w, P_MIN)).mean()
                if nll < best[0]:
                    best = (nll, w)
        self.w_ = best[1]
        return self

    def predict(self, data):
        return sum(w * m.predict(data)
                   for w, m in zip(self.w_, self.models_) if w > 0)


class Solver(CompetSolver):
    name = "Ensemble"
    requirements = ["pytorch:pytorch"]

    def get_model(self, meta):
        return Pool(meta)
