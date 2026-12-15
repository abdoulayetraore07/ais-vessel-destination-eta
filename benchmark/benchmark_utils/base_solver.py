"""Submission contract.

A submission is a **valid benchopt solver**: a folder with a ``submission.py``
defining ``class Solver(CompetSolver)``. All its Python code lives in that
single file (benchopt loads it by path, so sibling ``.py`` files cannot be
imported); the folder may also hold non-code files (weights, configs) read
from ``meta["submission_dir"]``. Participants implement:

- ``get_model(self, meta)`` -> model (required): build the untrained model.
  ``meta`` holds ``classes`` (the K destinations), ``places`` (ports and
  anchorages of the congestion columns), ``time_edges`` (the 13 time bins,
  hours) and ``submission_dir``.
- ``fit(self, model, train)`` (optional): train it on ``train``, an
  :class:`benchmark_utils.data.AISData` whose ``samples`` carry the targets
  ``y_port`` (class id) and ``y_hours`` (hours left). Defaults to
  ``model.fit(train)``. It runs on the platform, within the time limit.

The trained model must expose ``model.predict(data) -> ndarray (n, K, 13)``:
for each sample of ``data`` (an ``AISData`` without targets, rows in the
order of ``data.samples``), a joint probability table over destination x
time bin. Rows are renormalized by the metric; zeros are allowed but are
floored at ``P_MIN`` when they turn out to be the truth.
"""

import inspect
from pathlib import Path

from benchopt import BaseSolver


class CompetSolver(BaseSolver):
    """Base class for all submissions (and the built-in baselines).

    The competition image fixes the available packages: submissions cannot
    install extra ones.
    """

    requirements = []

    sampling_strategy = "run_once"

    def set_objective(self, train, meta):
        self.train = train
        submission_dir = Path(inspect.getfile(type(self))).parent
        self.model = self.get_model({**meta, "submission_dir": submission_dir})

    def run(self, _):
        self.fit(self.model, self.train)

    def get_result(self):
        return dict(model=self.model)

    # --- to be implemented by the submission ---------------------------

    def get_model(self, meta):
        """Build and return the (untrained) model."""
        raise NotImplementedError

    def fit(self, model, train):
        """Train the model in place."""
        model.fit(train)
