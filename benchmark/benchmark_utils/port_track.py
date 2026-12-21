"""Port model, then a real track: the engine of baselines B4 and B5."""

import numpy as np

from .metric import M_SCENARIOS, positions
from .port_model import FactorizedHGB
from .tracks import (TrackLibrary, dead_reckoning, kinematic_key,
                     last_state, repeat_paths, sample_outcomes)


class PortThenTrack:

    match, tau, stratified = "position", np.inf, False

    def __init__(self, meta, seed=0):
        self.meta, self.seed = meta, seed

    def fit(self, train):
        self.port_ = FactorizedHGB(self.meta, seed=self.seed).fit(train)
        self.lib_ = TrackLibrary(train)
        Y, _ = positions(train.samples)
        self.box_ = (Y.reshape(-1, 2).min(0), Y.reshape(-1, 2).max(0))
        return self

    def predict_proba(self, data):
        return self.port_.predict(data)

    def predict(self, data):
        P = self.predict_proba(data)
        rng = np.random.default_rng(self.seed)
        cs, bs = sample_outcomes(P, M_SCENARIOS, rng, self.stratified)
        X0, sog, cog = last_state(data)
        fb = repeat_paths(dead_reckoning(X0, sog, cog, self.box_))
        return self.lib_.borrow(cs, bs, X0, kinematic_key(X0, sog, cog), fb,
                                self.match, self.tau)
