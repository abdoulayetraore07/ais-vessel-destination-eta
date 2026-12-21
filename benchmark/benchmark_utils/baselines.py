"""Building blocks shared by the built-in baselines and the starting kit.

Everything here is optional for participants: a submission only needs a
``predict`` returning a ``(n, K, 13)`` table.
"""

import re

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


def crew_key(s):
    """Normalize a crew-typed destination: upper case, last leg of "A > B",
    letters only ("DK AAR", "dk-aar" -> "DKAAR"). Empty for missing."""
    s = "" if s is None or s != s else str(s).upper()
    return re.sub(r"[^A-Z]", "", s.split(">")[-1])


class CrewEncoder:
    """What the crew's destination string says about the next stop:
    ``P(k | string)`` from the training co-occurrences, shrunk towards the
    prior with ``a`` pseudo-counts (an unseen string gives the prior).

    ``fit_transform`` encodes the training rows out of fold (ship-grouped),
    so that a model trained on these features sees the same noise as on new
    data; ``transform`` encodes new rows with the full table.
    """

    def __init__(self, n_classes, a=3.0, n_folds=5, seed=0):
        self.K, self.a, self.n_folds, self.seed = n_classes, a, n_folds, seed

    def _table(self, keys, y):
        import pandas as pd
        t = pd.crosstab(pd.Series(keys, name="key"),
                        pd.Series(y, name="y"))
        return t.reindex(columns=range(self.K), fill_value=0)

    def _encode(self, table, keys):
        cnt = table.reindex(keys).fillna(0).to_numpy()
        n = cnt.sum(1, keepdims=True)
        return (cnt + self.a * self.prior_) / (n + self.a), n[:, 0]

    def fit(self, samples):
        keys = samples["crew_dest"].map(crew_key).to_numpy()
        y = samples["y_port"].to_numpy(int)
        self.prior_ = np.bincount(y, minlength=self.K) + 0.5
        self.prior_ = self.prior_ / self.prior_.sum()
        self.table_ = self._table(keys, y)
        return self

    def transform(self, samples):
        """(n, K) P(k | string) and the training count of the string."""
        keys = samples["crew_dest"].map(crew_key).to_numpy()
        return self._encode(self.table_, keys)

    def fit_transform(self, samples):
        from sklearn.model_selection import GroupKFold
        self.fit(samples)
        keys = samples["crew_dest"].map(crew_key).to_numpy()
        y = samples["y_port"].to_numpy(int)
        P = np.zeros((len(samples), self.K))
        n = np.zeros(len(samples))
        for tr, te in GroupKFold(self.n_folds).split(
                keys, groups=samples["ship_id"]):
            P[te], n[te] = self._encode(self._table(keys[tr], y[tr]),
                                        keys[te])
        return P, n


def crew_class(train_samples, samples, n_classes):
    """The destination class each crew string points to: the most frequent
    next stop of that string in training (-1 for a string never seen).
    Used by the ``brier_crew`` score."""
    P, n = CrewEncoder(n_classes).fit(train_samples).transform(samples)
    return np.where(n > 0, P.argmax(axis=1), -1)
