import sys, numpy as np, pandas as pd
from pathlib import Path
R = Path('/home/user/ais/challenge'); sys.path.insert(0, str(R/'benchmark'))
from benchmark_utils.data import load_split
from benchmark_utils.metric import time_bin, TIME_EDGES, crew_brier, port_count_mse
from benchmark_utils.baselines import crew_class
H = Path('/home/user/data/bench_home')
tr, pub, prv = (load_split(H/'real'/s) for s in ('train', 'public', 'private'))
ref = pd.read_parquet(H/'reference/private.parquet').set_index('sample_id').loc[prv.samples.sample_id].reset_index()
S = pd.concat([pub.samples.drop(columns=['y_port', 'y_hours']), prv.samples], ignore_index=True)
Y = pd.DataFrame({'y_port': np.r_[pub.samples.y_port, ref.y_port], 'y_hours': np.r_[pub.samples.y_hours, ref.y_hours]})
Y['crew_class'] = crew_class(tr.samples, S, 82)
y, h = Y.y_port.to_numpy(int), Y.y_hours.to_numpy(); b = time_bin(h); n = len(y); r = np.arange(n)
npriv = len(ref); rp = np.arange(n - npriv, n)
Z = np.load('/home/user/ais/exp3/preds.npz'); rng = np.random.default_rng(0)
e = S.elapsed_h.to_numpy(); lo, hi = e/9, 9*e
print('truth inside [e/9,9e]:', ((h >= lo) & (h <= hi)).mean().round(3), '| n', n)
keep = (TIME_EDGES[None, 1:] > lo[:, None]) & (TIME_EDGES[None, :-1] < hi[:, None])
def boot(a, B=2000): return np.percentile([a[rng.integers(0, len(a), len(a))].mean() for _ in range(B)], [2.5, 97.5]).round(3)
for k in Z.files:
    P = Z[k].astype(float); P /= P.sum((1, 2), keepdims=True)
    nl = -np.log(np.maximum(P[r, y, b], 1e-6))
    Pm = P * keep[:, None, :]; Pm /= Pm.sum((1, 2), keepdims=True)
    d = -np.log(np.maximum(Pm[r, y, b], 1e-6)) - nl
    pw = P.sum(2)[r, y]; wh = -np.log(np.maximum(pw, 1e-6))
    # radio calls: resolve 'where' for the 10 % ships the model is least sure of
    ent = -(P.sum(2) * np.log(np.maximum(P.sum(2), 1e-12))).sum(1)
    kq = int(0.1 * n)
    def gain(order): i = order[:kq]; return wh[i].sum() / n
    g_ent, g_orc, g_rnd = gain(np.argsort(-ent)), gain(np.argsort(-wh)), wh.mean() * 0.1
    Yp = ref.assign(**{}); 
    pm = port_count_mse(ref, P[rp])
    print(f"{k:16s} NLL {nl.mean():.3f} where {wh.mean():.3f} | mask gain {d.mean():+.3f} {boot(d)} | brier {crew_brier(Y, P):.3f} | port_mse(priv) {pm:.3f} | 10% calls: entropy {g_ent:.3f} random {g_rnd:.3f} oracle {g_orc:.3f}")
