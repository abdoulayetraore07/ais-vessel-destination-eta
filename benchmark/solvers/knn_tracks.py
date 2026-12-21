"""B3, "in the wake of others": the 25 training ships whose state at the
cut was nearest (position, speed, course), and what they did next. Each
neighbour's real displacement is applied from the ship's position. No
destination model, no crew strings: a transparent reference."""

from scipy.spatial import cKDTree

from benchmark_utils.base_solver import CompetSolver
from benchmark_utils.metric import M_SCENARIOS, positions
from benchmark_utils.tracks import kinematic_key, last_state


class KNNTracks:

    def __init__(self, meta):
        self.meta = meta

    def fit(self, train):
        self.X0_, sog, cog = last_state(train)
        self.tree_ = cKDTree(kinematic_key(self.X0_, sog, cog))
        self.Y_, _ = positions(train.samples)
        return self

    def predict(self, data):
        X0, sog, cog = last_state(data)
        _, nb = self.tree_.query(kinematic_key(X0, sog, cog), M_SCENARIOS)
        return X0[:, None, None, :] + (self.Y_[nb]
                                       - self.X0_[nb][:, :, None, :])


class Solver(CompetSolver):
    name = "B3-knn-wake"

    def get_model(self, meta):
        return KNNTracks(meta)
