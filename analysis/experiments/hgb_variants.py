import sys, importlib.util, numpy as np, pandas as pd
from pathlib import Path
R = Path('/home/user/ais/challenge'); sys.path.insert(0, str(R/'benchmark'))
from benchmark_utils.data import load_split, load_meta
import benchmark_utils.data as bud
H = Path('/home/user/data/bench_home')
tr, pub, prv = (load_split(H/'real'/s) for s in ('train', 'public', 'private'))
meta = load_meta(H/'real'/'meta'); meta['submission_dir'] = R
ref = pd.read_parquet(H/'reference/private.parquet')
prv.samples = prv.samples.merge(ref[['sample_id', 'y_port', 'y_hours']], on='sample_id')
fr = pd.read_parquet('/home/user/ais/exp2/fresh.parquet')
FCOLS = ['dest_age_h', 'eta_age_h', 'dest_changed', 'n_dest_chg']
for d in (tr, pub, prv):
    d.samples = d.samples.merge(fr, on='sample_id', how='left')
spec = importlib.util.spec_from_file_location('hgb', R/'benchmark/solvers/hgb_factorized.py')
hgb = importlib.util.module_from_spec(spec); spec.loader.exec_module(hgb)
orig_tf = bud.tabular_features
variant = sys.argv[1]
def tf(data, classes):
    f = orig_tf(data, classes)
    if variant == 'fresh':
        for c in FCOLS:
            f[c] = data.samples[c].to_numpy(float)
    return f
hgb.tabular_features = tf
class W(hgb.FactorizedHGB):
    def _fit_models(self, f, y, pc=None):
        if variant != 'weighted':
            return super()._fit_models(f, y, pc)
        w = 1.0 / y.groupby('ship_id')['ship_id'].transform('size').to_numpy()
        w = w / w.mean()
        import sklearn.ensemble as se
        orig = {}
        for C in (se.HistGradientBoostingClassifier, se.HistGradientBoostingRegressor):
            orig[C] = C.fit
            C.fit = (lambda o: lambda self, X, yy, sample_weight=None: o(self, X, yy, sample_weight=w))(orig[C])
        try:
            return super()._fit_models(f, y, pc)
        finally:
            for C, o in orig.items(): C.fit = o
m = W(meta).fit(tr)
P = {n: m.predict(d.drop_targets()) for n, d in (('pub', pub), ('prv', prv))}
np.savez(f'/home/user/ais/exp2/P_{variant}.npz', **P)
print(variant, 'beta', m.beta_, 'T', m.T_, 'lam', m.lam_)
