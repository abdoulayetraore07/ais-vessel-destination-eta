"""Baseline 0: the training frequency of each (destination, time bin), the
same prediction for every ship. Any useful model must beat it."""

from benchmark_utils.base_solver import CompetSolver
from benchmark_utils.baselines import Prior


class Solver(CompetSolver):
    name = "Dummy"

    def get_model(self, meta):
        return Prior(meta)
