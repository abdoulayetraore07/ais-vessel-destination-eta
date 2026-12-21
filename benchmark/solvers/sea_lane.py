"""B5, the strongest baseline: B4 with three changes, each measured on the
v3 test (energy score in km, B4 minus the variant, public / private, z):

- the borrowed track is the nearest in position AND motion (speed, course),
  not in position only: +4.5 / +4.6 km (z 10);
- the shift between the ship and the borrowed track fades with the
  horizon (``tau`` = 8 h, chosen on the training set with the true
  outcomes), so that late positions follow the real lanes and berths;
- the 25 outcomes are drawn one per 1/25 slice of the probability (less
  sampling noise, same distribution): with both, +8.1 / +6.1 km (z 11 / 7).

The same gap (9.2 to 9.4 km) holds when both are trained on June-July and
scored on August, September, October or November-December."""

from benchmark_utils.base_solver import CompetSolver
from benchmark_utils.port_track import PortThenTrack


class SeaLane(PortThenTrack):
    match, tau, stratified = "kinematic", 8.0, True


class Solver(CompetSolver):
    name = "B5-sea-lane"

    def get_model(self, meta):
        return SeaLane(meta)
