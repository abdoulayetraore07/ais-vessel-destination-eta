"""Building blocks shared by the built-in baselines and the starting kit.

Everything here is optional for participants: a submission only needs a
``predict`` returning a ``(n, K, 13)`` table.
"""

import numpy as np

from .metric import N_BINS, time_bin


def joint_counts(samples, n_classes, weights=None):
    """(K, 13) histogram of the training (destination, time bin) pairs."""
    C = np.zeros((n_classes, N_BINS))
    np.add.at(C, (samples["y_port"].to_numpy(int),
                  time_bin(samples["y_hours"])), 1 if weights is None
              else weights)
    return C


class Prior:
    """The training frequency of each (destination, time bin), the same for
    every ship: the score to beat. Laplace smoothing keeps every cell > 0."""

    def __init__(self, meta, alpha=0.5):
        self.n_classes = len(meta["classes"])
        self.alpha = alpha

    def fit(self, train):
        C = joint_counts(train.samples, self.n_classes) + self.alpha
        self.P_ = C / C.sum()
        return self

    def predict(self, data):
        return np.broadcast_to(self.P_, (len(data), *self.P_.shape)).copy()


def bin_probs_lognormal(mu, sigma, edges=None):
    """P(time bin) when log(hours) ~ Laplace(mu, sigma); mu, sigma broadcast.

    A Laplace residual (heavier tails than a Gaussian) on the log scale
    matches the observed errors of a point ETA model, which are roughly
    multiplicative (a 20 % speed change shifts a 2 h and a 40 h arrival by
    the same factor).
    """
    from .metric import TIME_EDGES
    e = TIME_EDGES if edges is None else edges
    loge = np.log(np.clip(e, 1e-3, 1e6))
    z = (loge - np.asarray(mu)[..., None]) / np.asarray(sigma)[..., None]
    cdf = np.where(z < 0, 0.5 * np.exp(np.minimum(z, 0)),
                   1 - 0.5 * np.exp(-np.maximum(z, 0)))
    cdf[..., 0], cdf[..., -1] = 0.0, 1.0
    return np.diff(cdf, axis=-1)


def temper(P, T):
    """Soften (T > 1) or sharpen (T < 1) class probabilities along axis -1."""
    L = np.log(np.maximum(P, 1e-12)) / T
    L -= L.max(axis=-1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(axis=-1, keepdims=True)
