"""Baseline: believe the crew, and nothing else (the human reference).

Ships broadcast a destination and an ETA typed by the crew. This baseline
ignores the track and turns these two fields into a forecast:

- where: ``P(k | destination string)`` from the training co-occurrences
  (:class:`CrewEncoder`, shrunk to the prior; an unseen string gives the
  prior);
- when: a Laplace distribution on log(hours) around the crew ETA, when it
  is in the future, mixed (weight ``w``) with the training distribution of
  the time bins given the destination; without an ETA, that distribution.

The shrinkage ``a``, the Laplace scale and ``w`` are fitted on half of the
training ships and scored on the other half. Beating this baseline on both
"where" and "when" is the point of the challenge.
"""

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from benchmark_utils.base_solver import CompetSolver
from benchmark_utils.baselines import (
    CrewEncoder, bin_probs_lognormal, joint_counts)
from benchmark_utils.metric import P_MIN, time_bin


class CrewOnly:

    def __init__(self, meta):
        self.K = len(meta["classes"])

    def _forecast(self, enc, when_k, s, sigma, w):
        Pk, _ = enc.transform(s)
        P = Pk[:, :, None] * when_k[None]
        eta = s["crew_eta_h"].to_numpy(float)
        has = np.isfinite(eta) & (eta > 0)
        if has.any():
            tb = bin_probs_lognormal(np.log(eta[has]), sigma)
            P[has] = Pk[has, :, None] * ((1 - w) * when_k[None]
                                         + w * tb[:, None, :])
        return P

    @staticmethod
    def _when_k(samples, K):
        C = joint_counts(samples, K) + 0.5
        return C / C.sum(1, keepdims=True)

    def fit(self, train):
        s = train.samples.reset_index(drop=True)
        a_, b_ = next(GroupShuffleSplit(1, test_size=0.5, random_state=0)
                      .split(s, groups=s["ship_id"]))
        sa, sb = s.iloc[a_], s.iloc[b_].reset_index(drop=True)
        wk = self._when_k(sa, self.K)
        yk, yb = sb["y_port"].to_numpy(int), time_bin(sb["y_hours"])

        def nll(P):
            return -np.log(np.maximum(P[np.arange(len(sb)), yk, yb],
                                      P_MIN)).mean()
        best = (np.inf, None)
        for a in (1.0, 3.0, 10.0, 30.0):
            enc = CrewEncoder(self.K, a=a).fit(sa)
            for sigma in (0.2, 0.35, 0.6):
                for w in (0.3, 0.6, 0.9):
                    v = nll(self._forecast(enc, wk, sb, sigma, w))
                    if v < best[0]:
                        best = (v, (a, sigma, w))
        a, self.sigma_, self.w_ = best[1]
        self.enc_ = CrewEncoder(self.K, a=a).fit(s)
        self.when_k_ = self._when_k(s, self.K)
        return self

    def predict(self, data):
        return self._forecast(self.enc_, self.when_k_, data.samples,
                              self.sigma_, self.w_)


class Solver(CompetSolver):
    name = "Crew-only"

    def get_model(self, meta):
        return CrewOnly(meta)
