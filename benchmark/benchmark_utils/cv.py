"""Forward-chaining cross-validation, shaped like the test.

The test is the future of the training period, with one sample per ship
and about a third of its ships never seen in training. A ship-grouped
K-fold gives 0 % of seen ships in validation, so its score does not look
like the test score. This splitter:

- validates on one block of days (the last ``n_splits`` blocks of the
  training period, in order) and trains only on trips that ARRIVED at
  least ``embargo_days`` before that block starts (no overlap in time);
- keeps out of the fold's training set a hashed share ``holdout`` of the
  ships, as the test keeps out a share of the ships;
- validates on one random sample per ship, as in the test.

On the organizer data (``holdout=0.10``, embargo 3 days) the share of
validation ships seen in the fold's training set is 61 / 67 / 71 %
(public test: 66.5 %). ``cv_day`` (day of the cut since the start of the
training period) is in the training samples only.
"""
import hashlib

import numpy as np


def _u(ship_id):
    h = hashlib.sha256(f"cv-{ship_id}".encode()).hexdigest()
    return int(h[:8], 16) / 2**32


class ForwardChain:
    def __init__(self, n_splits=3, embargo_days=3, holdout=0.10, seed=0):
        self.n_splits, self.embargo_days = n_splits, embargo_days
        self.holdout, self.seed = holdout, seed

    def get_n_splits(self, *args, **kwargs):
        return self.n_splits

    def split(self, X, y=None, groups=None):
        day = X["cv_day"].to_numpy(float)
        arrive = day + X["y_hours"].to_numpy(float) / 24.0
        ships = X["ship_id"].to_numpy()
        out = np.array([_u(s) < self.holdout for s in ships])
        edges = np.linspace(day.min(), day.max() + 1e-9,
                            self.n_splits + 3)[2:]  # 2 blocks min to train
        rng = np.random.default_rng(self.seed)
        for k in range(self.n_splits):
            lo, hi = edges[k], edges[k + 1]
            va = np.where((day >= lo) & (day < hi))[0]
            va = va[rng.permutation(len(va))]
            _, first = np.unique(ships[va], return_index=True)
            va = np.sort(va[first])
            tr = np.where((arrive < lo - self.embargo_days) & ~out)[0]
            yield tr, va
