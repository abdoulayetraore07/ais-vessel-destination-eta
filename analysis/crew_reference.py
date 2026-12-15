"""Organizer-side human reference: what the crew typed in the AIS message.

Ships broadcast a free-text Destination and an ETA typed by the crew. They
are NOT given to participants (the challenge is about what the movement
tells). This script turns them into a probabilistic forecast, fitted on the
training trips, and scores it like a submission on the test trips:

- where: P(k | destination string) from the training co-occurrences of the
  normalized string and the true next stop, shrunk to the prior with
  pseudo-count ``a`` (unknown strings fall back to the prior);
- when: a Laplace distribution on log(hours) around the crew ETA (when
  present, in the future and the string maps to a port), mixed with the
  training distribution of the time bins given the destination.

    python crew_reference.py CHALLENGE_DIR DATA_HOME
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC, HOME = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark"))
from benchmark_utils.baselines import bin_probs_lognormal, joint_counts  # noqa
from benchmark_utils.metric import P_MIN, all_scores, time_bin  # noqa


def norm(s):
    s = (s or "").upper()
    s = s.split(">")[-1]  # "A > B": the final leg is typed last
    return re.sub(r"[^A-Z]", "", s)


def load(split):
    crew = pd.read_parquet(SRC / "reference" / f"crew_{split}.parquet")
    if split == "train":
        lab = pd.read_parquet(SRC / "train" / "samples.parquet")
    else:
        lab = pd.read_parquet(SRC / "private" / "labels.parquet")
        lab = lab.merge(
            pd.read_parquet(SRC / "test" / "samples.parquet")[
                ["sample_id", "ship_id"]
            ],
            on="sample_id",
        )
    d = lab.merge(crew, on="sample_id")
    d["key"] = d["destination"].map(norm)
    eta = pd.to_datetime(
        d["eta"], format="%d/%m/%Y %H:%M:%S", errors="coerce", utc=True
    )
    epoch = (eta - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    d["eta_h"] = (epoch - d["t_cut"]) / 3600
    d.loc[eta.isna() | (d["eta_h"] <= 0) | (d["eta_h"] > 240), "eta_h"] = (
        np.nan
    )
    return d


def forecast(tr, te, K, a, sigma, w):
    C = joint_counts(tr, K) + 0.5
    prior_k = C.sum(1) / C.sum()
    when_k = C / C.sum(1, keepdims=True)
    tab = tr.groupby(["key", "y_port"]).size().unstack(fill_value=0)
    tab = tab.reindex(columns=range(K), fill_value=0)
    cnt = tab.reindex(te["key"]).fillna(0).to_numpy()
    Pk = (cnt + a * prior_k) / (cnt.sum(1, keepdims=True) + a)
    P = Pk[:, :, None] * when_k[None]
    has = te["eta_h"].notna().to_numpy() & (cnt.sum(1) > 0)
    if has.any():
        tb = bin_probs_lognormal(np.log(te["eta_h"].to_numpy()[has]), sigma)
        P[has] = Pk[has, :, None] * (
            (1 - w) * when_k[None] + w * tb[:, None, :]
        )
    return P


def nll(d, P):
    return -np.log(
        np.maximum(
            P[
                np.arange(len(d)),
                d["y_port"].to_numpy(int),
                time_bin(d["y_hours"]),
            ],
            P_MIN,
        )
    ).mean()


def main():
    K = len(pd.read_parquet(SRC / "classes.parquet"))
    tr, te = load("train"), load("test")
    # fit (a, sigma, w) on the training trips, by ship-grouped halves
    ships = tr["ship_id"].unique()
    rng = np.random.default_rng(0)
    half = set(rng.choice(ships, len(ships) // 2, replace=False))
    m = tr["ship_id"].isin(half)
    best = min(
        (
            (a, s, w)
            for a in (1, 3, 10, 30)
            for s in (0.2, 0.35, 0.6)
            for w in (0.3, 0.6, 0.9)
        ),
        key=lambda p: nll(tr[~m], forecast(tr[m], tr[~m], K, *p)),
    )
    P = forecast(tr, te, K, *best)
    seen = te["ship_id"].isin(set(tr["ship_id"]))
    res = {
        **all_scores(te, P, "test"),
        "params": best,
        "nll_test_A": float(nll(te[seen], P[seen.to_numpy()])),
        "nll_test_B": float(nll(te[~seen], P[(~seen).to_numpy()])),
        "share_with_eta": float(te["eta_h"].notna().mean()),
        "share_known_string": float(te["key"].isin(set(tr["key"])).mean()),
    }
    print(json.dumps(res, indent=1, default=float))
    (SRC / "crew_reference_scores.json").write_text(
        json.dumps(res, default=float)
    )


if __name__ == "__main__":
    main()
