"""B1, the textbook forecast: straight on, at the current speed and course
(25 identical scenarios). Worse than B0 beyond 8 h: ships turn, slow down
and berth, a straight line does not."""

from benchmark_utils.base_solver import CompetSolver
from benchmark_utils.metric import positions
from benchmark_utils.tracks import dead_reckoning, last_state, repeat_paths


class DeadReckoning:

    def __init__(self, meta):
        self.meta = meta

    def fit(self, train):
        Y, _ = positions(train.samples)  # stay inside the area seen
        self.box_ = (Y.reshape(-1, 2).min(0), Y.reshape(-1, 2).max(0))
        return self

    def predict(self, data):
        X0, sog, cog = last_state(data)
        return repeat_paths(dead_reckoning(X0, sog, cog, self.box_))


class Solver(CompetSolver):
    name = "B1-dead-reckoning"

    def get_model(self, meta):
        return DeadReckoning(meta)
