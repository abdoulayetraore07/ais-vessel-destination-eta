"""B0, the floor: the ship stays where it is (25 identical scenarios)."""

from benchmark_utils.base_solver import CompetSolver
from benchmark_utils.tracks import last_state, repeat_paths


class Static:

    def __init__(self, meta):
        self.meta = meta

    def fit(self, train):
        return self

    def predict(self, data):
        X0, _, _ = last_state(data)
        return repeat_paths(X0[:, None, :].repeat(6, axis=1))


class Solver(CompetSolver):
    name = "B0-static"

    def get_model(self, meta):
        return Static(meta)
