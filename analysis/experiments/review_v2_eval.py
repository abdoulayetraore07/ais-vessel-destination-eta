import sys, re, numpy as np, pandas as pd
from pathlib import Path
R = Path('/home/user/ais/challenge'); sys.path.insert(0, str(R/'benchmark'))
from benchmark_utils.data import load_split, load_meta
from benchmark_utils.metric import time_bin, TIME_EDGES
H = Path('/home/user/data/bench_home')
tr, pub, prv = (load_split(H/'real'/s) for s in ('train', 'public', 'private'))
ref = pd.read_parquet(H/'reference/private.parquet').set_index('sample_id').loc[prv.samples.sample_id]
S = pd.concat([pub.samples.drop(columns=['y_port','y_hours']), prv.samples], ignore_index=True)
y = np.r_[pub.samples.y_port, ref.y_port].astype(int); h = np.r_[pub.samples.y_hours, ref.y_hours]; b = time_bin(h)
n = len(y); r = np.arange(n); rng = np.random.default_rng(0)
cls = load_meta(H/'real/meta')['classes']; ports = np.where(cls.kind.to_numpy() == 'berth')[0]
def ld(f): z = np.load(f); P = np.concatenate([z['pub'], z['prv']]); return P / P.sum((1, 2), keepdims=True)
old = np.load('/home/user/ais/exp/preds.npz')
Ps = {k: ld(f'P_{k}.npz') for k in ('base', 'fresh', 'weighted')}
Ps['crew'] = (lambda P: P / P.sum((1, 2), keepdims=True))(np.concatenate([old['crew_only_pub'], old['crew_only_prv']]))
Ps['dummy'] = (lambda P: P / P.sum((1, 2), keepdims=True))(np.concatenate([old['dummy_pub'], old['dummy_prv']]))
def nll(P, i=r): return -np.log(np.maximum(P[i, y[i], b[i]], 1e-6))
def where(P, i=r): return -np.log(np.maximum(P[i, y[i]].sum(1), 1e-6))
def boot(a, B=2000):
    m = [a[rng.integers(0, n, n)].mean() for _ in range(B)]; return np.percentile(m, [2.5, 97.5])
print('== NLL (pub+priv, n=%d)' % n)
for k, P in Ps.items():
    fl = (P[r, y, b] < 1e-6).sum()
    print(f'{k:9s} NLL {nll(P).mean():.3f} where {where(P).mean():.3f} floor hits {fl}')
for k in ('fresh', 'weighted'):
    d = nll(Ps[k]) - nll(Ps['base']); dw = where(Ps[k]) - where(Ps['base'])
    print(f'delta {k}-base NLL {d.mean():+.4f} CI {boot(d).round(4)} | where {dw.mean():+.4f} CI {boot(dw).round(4)}')
# --- horizon mask [e/9, 9e]
e = S.elapsed_h.to_numpy(); lo, hi = e / 9, 9 * e
inb = (h >= lo - 1e-6) & (h <= hi + 1e-6)
print('== horizon: truth inside [e/9, 9e]:', inb.mean().round(4))
E = TIME_EDGES; keep = (E[None, 1:] > lo[:, None]) & (E[None, :-1] < hi[:, None])   # n x 13 overlap
for k in ('base', 'crew', 'dummy'):
    P = Ps[k] * keep[:, None, :]; P = P / P.sum((1, 2), keepdims=True)
    d = nll(P) - nll(Ps[k])
    print(f'mask gain {k}: {d.mean():+.4f} CI {boot(d).round(4)}; mass outside before mask {(Ps[k]*(~keep[:,None,:])).sum((1,2)).mean():.3f}')
# bins fully excluded: how often is bin 0 ([0,1h]) excluded and how much
print('share with [0,1h] impossible (e>9h):', (e > 9).mean().round(3), '; share with remaining capped <=4.5h (e<=0.5h):', (e <= 0.5).mean().round(3))
# --- planner
def plan(P, idx=r):
    p = P[idx][:, ports, :9].sum(2); yy, bb = y[idx], b[idx]
    O = np.array([((yy == k) & (bb < 9)).sum() for k in ports]); Ex = p.sum(0); V = (p*(1-p)).sum(0)
    return np.abs(O-Ex).sum()/O.sum(), ((O-Ex)**2/np.maximum(V, 1e-9))[V > .5].mean(), ((O-Ex)**2).mean()
for k, P in Ps.items():
    a, z, m = plan(P); print(f'planner {k:9s} count err {a:.3f} z2 {z:.2f} mse {m:.2f}')
# --- Brier discordance (crew class = argmax where of Crew-only, crew_dest present)
has = S.crew_dest.fillna('').str.len().to_numpy() > 0
c = Ps['crew'].sum(2).argmax(1); zz = (y != c)
print('== crew present', has.mean().round(3), '; crew argmax wrong (among present)', zz[has].mean().round(3))
for k in ('crew', 'base', 'fresh', 'weighted'):
    q = 1 - Ps[k].sum(2)[r, c]
    print(f'Brier discordance {k:9s} {((q-zz)**2)[has].mean():.4f}')
d = ((1-Ps['base'].sum(2)[r, c]-zz)**2 - (1-Ps['crew'].sum(2)[r, c]-zz)**2)[has]
m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
print('Brier base-crew', d.mean().round(4), np.percentile(m, [2.5, 97.5]).round(4))
d = ((1-Ps['fresh'].sum(2)[r, c]-zz)**2 - (1-Ps['base'].sum(2)[r, c]-zz)**2)[has]
m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
print('Brier fresh-base', d.mean().round(4), np.percentile(m, [2.5, 97.5]).round(4))
