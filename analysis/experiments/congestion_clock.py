import re, numpy as np, pandas as pd, polars as pl
H = '/home/user/data/bench_home/real'
tr = pd.read_parquet(f'{H}/train/samples.parquet'); te = pd.concat([pd.read_parquet(f'{H}/{s}/samples.parquet') for s in ('public','private')])
M = r'\b(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|SEPT|OCT|NOV|DEC|JANUAR|FEBRUAR|MARTS|MAJ|JUNI|JULI|OKT|DEZ)\b'
for n, d in (('train', tr), ('test', te)):
    s = d.crew_dest.fillna('').str.upper()
    m = s.str.extract(M, expand=False)
    print(n, 'month word in crew_dest:', round(m.notna().mean()*100, 2), '%', m.value_counts().head(6).to_dict())
    print(n, 'crew_eta_h NaN', round(d.crew_eta_h.isna().mean()*100,1), '% ; median', round(d.crew_eta_h.median(),1), '; <0', round((d.crew_eta_h<0).mean()*100,1), '%')
seen = te.ship_id.isin(set(tr.ship_id)).mean(); print('test seen ships', round(seen*100,1), '%')
# congestion fingerprint: nearest neighbour in congestion space vs true time gap (test)
k = pl.read_parquet('/home/user/data/work/keys_test.parquet').to_pandas().set_index('sample_id')
C = pd.concat([pd.read_parquet(f'{H}/{s}/congestion.parquet') for s in ('public','private')]).set_index('sample_id')
t = k.loc[C.index, 't_cut'].to_numpy()/3600; X = C.to_numpy(float)
from sklearn.neighbors import NearestNeighbors
nn = NearestNeighbors(n_neighbors=2).fit(X); d, i = nn.kneighbors(X)
gap = np.abs(t - t[i[:,1]]); rnd = np.abs(t - np.random.default_rng(0).permutation(t))
print('congestion NN time gap: median %.1f h (random pairs %.1f h); share <=2h %.1f%%' % (np.median(gap), np.median(rnd), (gap<=2).mean()*100))
# can congestion date a sample? regress absolute time on congestion within test (5-fold)
from sklearn.ensemble import HistGradientBoostingRegressor as R
from sklearn.model_selection import cross_val_predict
p = cross_val_predict(R(max_iter=200), X, t, cv=5)
print('time from congestion: MAE %.1f h (predict-the-mean MAE %.1f h)' % (np.abs(p-t).mean(), np.abs(t-t.mean()).mean()))
