"""Building blocks of the Sea-Lane baselines (optional for participants).

All positions are in the km frame of the data (``x_km``, ``y_km``).
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .metric import HORIZONS_H, M_SCENARIOS, positions, time_bin

H = HORIZONS_H.astype(float)


def last_state(data):
    """Position (n, 2) km, speed (knots) and course (radians) at the cut."""
    last = data.last_point()
    X0 = last[["x_km", "y_km"]].to_numpy(float)
    sog = last["sog"].fillna(0).to_numpy(float)
    cog = np.radians(last["cog"].fillna(0).to_numpy(float))
    return X0, sog, cog


def kinematic_key(X0, sog, cog):
    """Where the ship is and how it moves: 10 km ~ 3 knots ~ 20 degrees."""
    return np.column_stack([X0 / 10.0, 3 * np.sin(cog), 3 * np.cos(cog),
                            sog / 3.0])


def repeat_paths(P, m=M_SCENARIOS):
    """(n, 6, 2) -> (n, m, 6, 2): m copies of a single path."""
    return np.repeat(np.asarray(P, float)[:, None], m, axis=1)


def dead_reckoning(X0, sog, cog, box=None):
    """Straight line at the current speed and course, (n, 6, 2)."""
    v = sog * 1.852  # km/h
    d = np.stack([np.sin(cog), np.cos(cog)], axis=1)
    P = X0[:, None, :] + H[None, :, None] * (v[:, None, None] * d[:, None])
    if box is not None:
        P = np.clip(P, box[0], box[1])
    return P


class TrackLibrary:
    """The training ships' real futures, to borrow as scenarios.

    Each training sample gives its state at the cut and its observed
    positions at the six horizons. ``borrow`` takes, for each requested
    (destination, time bin), the training track with that outcome nearest to
    the ship (``match='position'``, or position + speed + course with
    ``match='kinematic'``) and moves it onto the ship: its displacement is
    applied from the ship's position, and with a finite ``tau`` (hours) the
    shift fades out with the horizon, so that late positions follow the real
    lanes and berths of the borrowed track.
    """

    def __init__(self, train):
        s = train.samples.reset_index(drop=True)
        self.X0, sog, cog = last_state(train)
        self.K = kinematic_key(self.X0, sog, cog)
        self.Y, _ = positions(s)
        self.yc = s["y_port"].to_numpy(int)
        self.yb = time_bin(s["y_hours"].to_numpy())
        self._trees = {}

    def _tree(self, c, b):
        if (c, b) not in self._trees:
            ii = np.flatnonzero((self.yc == c) & (self.yb == b))
            if ii.size == 0:
                ii = np.flatnonzero(self.yc == c)
            self._trees[(c, b)] = None if ii.size == 0 else (
                cKDTree(self.X0[ii]), cKDTree(self.K[ii]), ii)
        return self._trees[(c, b)]

    def borrow(self, cs, bs, X0, K, fallback, match="position",
               tau=np.inf):
        """Scenarios (n, M, 6, 2) for the outcomes ``cs``, ``bs`` (n, M)."""
        n, M = cs.shape
        out = np.array(fallback, float, copy=True)
        fade = (np.exp(-H / tau) if np.isfinite(tau) else np.ones(6))[:, None]
        req = pd.DataFrame({"c": cs.ravel(), "b": bs.ravel(),
                            "i": np.repeat(np.arange(n), M),
                            "m": np.tile(np.arange(M), n)})
        for (c, b), g in req.groupby(["c", "b"]):
            t = self._tree(c, b)
            if t is None:
                continue
            i, m = g["i"].to_numpy(), g["m"].to_numpy()
            if match == "position":
                _, j = t[0].query(X0[i])
            else:
                _, j = t[1].query(K[i])
            j = t[2][j]
            out[i, m] = self.Y[j] + fade[None] * (X0[i] - self.X0[j])[:, None]
        return out


def sample_outcomes(P, m=M_SCENARIOS, rng=None, stratified=False):
    """Draw m (destination, time bin) pairs per row of the joint tables P
    (n, K, 13). ``stratified``: one draw in each 1/m slice of the
    cumulative probability (less sampling noise, same distribution)."""
    rng = np.random.default_rng(0) if rng is None else rng
    n, K, B = P.shape
    cum = np.cumsum(P.reshape(n, -1), axis=1)
    cum /= cum[:, -1:]
    if stratified:
        u = (np.arange(m)[None] + rng.random((n, 1))) / m
        u = u[:, rng.permutation(m)]
    else:
        u = rng.random((n, m))
    idx = np.minimum((cum[:, None, :] < u[:, :, None]).sum(2), K * B - 1)
    return idx // B, idx % B
