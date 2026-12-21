"""Shared pieces for the round-5 checks of Sea-Lane Oracle."""
import sys, importlib.util, numpy as np, pandas as pd, polars as pl
from pathlib import Path
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor
R = Path('/home/user/ais/challenge'); sys.path.insert(0, str(R / 'benchmark'))
from benchmark_utils.data import load_split, load_meta, AISData, tabular_features
from benchmark_utils.metric import TIME_EDGES
from benchmark_utils.baselines import crew_class
H = Path('/home/user/data/bench_home'); E5 = Path('/home/user/ais/exp5'); HS = np.array([1, 2, 4, 8, 16, 24], float)

def km(lat, lon): return (lon - 10.5) * 111.32 * np.cos(np.radians(56)), (lat - 56.0) * 110.57
def unkm(x, y): return 56.0 + y / 110.57, 10.5 + x / (111.32 * np.cos(np.radians(56)))

def load_all():
    tr, pub, prv = (load_split(H / 'real' / s) for s in ('train', 'public', 'private'))
    meta = load_meta(H / 'real' / 'meta')
    ref = pd.read_parquet(H / 'reference/private.parquet').set_index('sample_id').loc[prv.samples.sample_id]
    te = AISData(pd.concat([pub.samples, prv.samples.assign(y_port=ref.y_port.to_numpy(), y_hours=ref.y_hours.to_numpy())], ignore_index=True),
                 pd.concat([pub.points, prv.points], ignore_index=True))
    return tr, te, len(pub.samples), meta

def targets(split, ids):
    t = pl.read_parquet(E5 / f't5_{split}.parquet').to_pandas()
    piv = lambda c: t.pivot_table(index='sample_id', columns='h', values=c, aggfunc='first').loc[ids]
    x, y = piv('x'), piv('y'); g = piv('gap_s'); fz = piv('frozen'); tc = piv('t_cut')[0].to_numpy()
    X0 = np.c_[x[0], y[0]]; Y = np.stack([np.c_[x[h], y[h]] for h in (1, 2, 4, 8, 16, 24)], 1)
    G = np.stack([g[h] for h in (1, 2, 4, 8, 16, 24)], 1).astype(float); F = np.stack([fz[h] for h in (1, 2, 4, 8, 16, 24)], 1).astype(bool)
    return X0, Y, G, F, tc

def kin(d, X0):
    l = d.last_point(); c = np.radians(l.cog.fillna(0).to_numpy()); s = l.sog.fillna(0).to_numpy()
    return np.c_[X0 / 10.0, np.sin(c) * 3, np.cos(c) * 3, s / 3], s, c

def load_solver():
    spec = importlib.util.spec_from_file_location('hgbf', R / 'benchmark/solvers/hgb_factorized.py')
    mm = importlib.util.module_from_spec(spec); spec.loader.exec_module(mm); return mm

def hgb_table(tr, te, meta, mm=None):
    mm = mm or load_solver(); meta = dict(meta); meta['submission_dir'] = R
    sv = mm.Solver.__new__(mm.Solver); md = sv.get_model(meta); sv.fit(md, tr)
    P = np.asarray(md.predict(te), float); return P / P.sum((1, 2), keepdims=True)

def no_crew(d):
    s = d.samples.copy(); s['crew_dest'] = None; s['crew_eta_h'] = np.nan; return AISData(s, d.points)

def tbin(yh): return np.searchsorted(TIME_EDGES, yh, side='right') - 1

def sample_keys(P, M, rng, stratified=False):
    n = len(P); cum = P.reshape(n, -1).cumsum(1); cum /= cum[:, -1:]
    u = (np.arange(M)[None] + rng.random((n, 1 if stratified else M))) / M if stratified else rng.random((n, M))
    if stratified: u = u[:, rng.permutation(M)]
    idx = np.minimum(np.array([np.searchsorted(cum[i], u[i]) for i in range(n)]), cum.shape[1] - 1)
    return idx // 13, idx % 13

class Library:
    """Training trips: position at the cut, kinematics, future positions, labels."""
    def __init__(self, X0, K, Y, yc, yb):
        self.X0, self.K, self.Y, self.yc, self.yb = X0, K, Y, yc, yb; self.cache = {}
    def cands(self, key):
        if key not in self.cache:
            ii = np.where((self.yc == key[0]) & (self.yb == key[1]))[0]
            if len(ii) == 0: ii = np.where(self.yc == key[0])[0]
            self.cache[key] = (cKDTree(self.X0[ii]), cKDTree(self.K[ii]), ii) if len(ii) else None
        return self.cache[key]
    def paths(self, cs, bs, X0, K, fallback, match='pos', tau=np.inf):
        n, M = cs.shape; out = fallback.copy()
        keys = pd.DataFrame({'c': cs.ravel(), 'b': bs.ravel(), 'i': np.repeat(np.arange(n), M), 'm': np.tile(np.arange(M), n)})
        dec = np.exp(-HS / tau)[:, None] if np.isfinite(tau) else np.ones((6, 1))
        for (c, b), g in keys.groupby(['c', 'b']):
            t = self.cands((c, b))
            if t is None: continue
            i, m = g.i.to_numpy(), g.m.to_numpy()
            _, j = (t[0].query(X0[i]) if match == 'pos' else t[1].query(K[i]))
            j = t[2][j]
            out[i, m] = self.Y[j] + dec[None] * (X0[i] - self.X0[j])[:, None, :]
        return out

def dead_reckoning(X0, sog, cog, lo, hi):
    v = sog * 1.852; dr = X0[:, None, :] + HS[None, :, None] * (v[:, None, None] * np.stack([np.sin(cog), np.cos(cog)], 1)[:, None, :])
    return np.clip(dr, lo, hi)

def hgb_det(Ftr, Ytr, X0tr, Fte, X0te):
    D = np.zeros((len(Fte), 6, 2))
    for j in range(6):
        for k in range(2):
            r = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=0)
            r.fit(Ftr, Ytr[:, j, k] - X0tr[:, k]); D[:, j, k] = r.predict(Fte)
    return X0te[:, None, :] + D

def feats(tr, d, cls):
    f = tabular_features(d, cls); f['crew_cls'] = crew_class(tr.samples, d.samples, 82); return f

# ---------------- scores ----------------
def es(X, Y, W=None, mask=None):
    """Empirical energy score per sample, 1/(2M^2) estimator. X (n,M,6,2), Y (n,6,2).
    W: per-horizon weights; mask: (n,6) bool, False = horizon left out (scaled by sqrt(6/k))."""
    X = np.asarray(X, float); Y = np.asarray(Y, float); n, M, nh = X.shape[:3]
    w = np.ones(nh) if W is None else np.asarray(W, float)
    X = X * w[None, None, :, None]; Y = Y * w[None, :, None]
    if mask is not None:
        X = X * mask[:, None, :, None]; Y = Y * mask[:, :, None]
    X = X.reshape(n, M, -1); Y = Y.reshape(n, -1)
    t1 = np.linalg.norm(X - Y[:, None], axis=2).mean(1)
    t2 = np.zeros(n)
    for m in range(M): t2 += np.linalg.norm(X - X[:, m:m + 1], axis=2).sum(1)
    s = t1 - t2 / (2 * M * M)
    if mask is not None: s = s * np.sqrt(nh / np.maximum(mask.sum(1), 1))
    return s

def es_h(X, Y):
    return np.stack([es(X[:, :, [j]], Y[:, [j]]) for j in range(X.shape[2])], 1)

def vs(X, Y, p=0.5):
    """Variogram score over the 15 horizon pairs, x and y separately, unit weights."""
    s = np.zeros(len(Y))
    for a in range(6):
        for b in range(a + 1, 6):
            for k in range(2):
                ey = np.abs(Y[:, a, k] - Y[:, b, k]) ** p; ex = (np.abs(X[:, :, a, k] - X[:, :, b, k]) ** p).mean(1)
                s += (ey - ex) ** 2
    return s

def paired(d, days, idx, B=2000, seed=0):
    d, dd = d[idx], days[idx]; n = len(d); se = d.std(ddof=1) / np.sqrt(n)
    u, inv = np.unique(dd, return_inverse=True); sums = np.bincount(inv, d); cnt = np.bincount(inv)
    rg = np.random.default_rng(seed); bs = []
    for _ in range(B):
        k = rg.integers(0, len(u), len(u)); bs.append(sums[k].sum() / cnt[k].sum())
    sb = float(np.std(bs, ddof=1))
    return dict(mean=round(float(d.mean()), 3), se=round(float(se), 3), z=round(float(d.mean() / se), 2),
                se_dayblock=round(sb, 3), z_dayblock=round(float(d.mean() / sb), 2))
