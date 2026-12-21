"""B4, where x when, then a real track: the v3 port model (gradient
boosting, factorized as destination x time to arrival, crew strings
included; ``benchmark_utils/port_model.py``) draws 25 (destination, time
bin) outcomes per ship; for each, the training track with that outcome
whose cut position is nearest is borrowed, its displacement applied from
the ship's position. Multimodal by construction (two plausible ports give
two bundles of scenarios), and every scenario is a route a ship sailed.

Also answers the optional port x time table (``predict_proba``)."""

from benchmark_utils.base_solver import CompetSolver
from benchmark_utils.port_track import PortThenTrack


class Solver(CompetSolver):
    name = "B4-port-then-track"

    def get_model(self, meta):
        return PortThenTrack(meta)
