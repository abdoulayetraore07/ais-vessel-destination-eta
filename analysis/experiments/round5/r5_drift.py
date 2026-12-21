"""Temporal drift: fit on trips that arrived before 1 Aug, score one sample per ship
in Aug, Sep, Oct (train period) and on the Nov-Dec test. Also applies the
pre-registered weighting rule (PREREG_weighting.md) on the August block."""
import json, time, numpy as np, pandas as pd, polars as pl
from datetime import datetime, timezone
from r5_common import *
t00 = time.time(); log = lambda *a: print(f'[{time.time()-t00:6.0f}s]', *a, flush=True)
ep = lambda *d: int(datetime(*d, tzinfo=timezone.utc).timestamp())
tr, te, npub, meta = load_all(); cls = meta['classes']
kt = pl.read_parquet('/home/user/data/work/keys_train.parquet').to_pandas().set_index('sample_id').loc[tr.samples.sample_id]
tcut, tarr = kt.t_cut.to_numpy(), kt.t_arr.to_numpy()
fit = np.where(tarr < ep(2026, 8, 1))[0]
blocks = {'aug': (ep(2026, 8, 4), ep(2026, 9, 1)), 'sep': (ep(2026, 9, 1), ep(2026, 10, 1)), 'oct': (ep(2026, 10, 1), ep(2026, 11, 1))}
rg = np.random.default_rng(0); ev = {}
for k, (a, b) in blocks.items():
    ii = np.where((tcut >= a) & (tcut < b))[0]; s = tr.samples.iloc[ii]
    ev[k] = ii[rg.permutation(len(ii))][~s.iloc[rg.permutation(len(ii))].ship_id.duplicated().to_numpy()] if False else ii[~pd.Series(s.ship_id.to_numpy()[np.argsort(rg.random(len(ii)))]).duplicated().to_numpy()]
log({k: len(v) for k, v in ev.items()}, 'fit', len(fit))
trf = tr.subset(fit)
X0all, Yall, Gall, _, _ = targets('train', tr.samples.sample_id); X0te, Yte, Gte, _, _ = targets('test', te.samples.sample_id)
sets = {k: (tr.subset(v), X0all[v], Yall[v], Gall[v]) for k, v in ev.items()}; sets['test_nov_dec'] = (te, X0te, Yte, Gte)
X0f, Yf = X0all[fit], Yall[fit]; Kf, _, _ = kin(trf, X0f)
lo, hi = np.nanmin(Yf.reshape(-1, 2), 0), np.nanmax(Yf.reshape(-1, 2), 0)
lib = Library(X0f, Kf, Yf, trf.samples.y_port.to_numpy(int), tbin(trf.samples.y_hours.to_numpy()))
mm = load_solver(); Ftr = feats(trf, trf, cls); res = {}
for k, (d, X0, Y, G) in sets.items():
    P = hgb_table(trf, d, meta, mm); K, sog, cog = kin(d, X0); dr = dead_reckoning(X0, sog, cog, lo, hi); M = 25; n = len(X0)
    S = {'B0_static': np.repeat(np.repeat(X0[:, None, None], 6, 2), M, 1),
         'B2_hgb_deterministic': np.repeat(hgb_det(Ftr, Yf, X0f, feats(trf, d, cls), X0)[:, None], M, 1)}
    _, nb = cKDTree(Kf).query(K, M); S['B3_knn_no_crew'] = X0[:, None, None, :] + (Yf[nb] - X0f[nb][:, :, None, :])
    cs, bs = sample_keys(P, M, np.random.default_rng(0)); S['B4b_hgb_paths'] = lib.paths(cs, bs, X0, K, np.repeat(dr[:, None], M, 1))
    cs, bs = sample_keys(P, M, np.random.default_rng(0), True); S['B5c_kin_warp_strat'] = lib.paths(cs, bs, X0, K, np.repeat(dr[:, None], M, 1), 'kin', 8.0)
    mk = ~(G > 7200)
    r = {'n': n}
    for nm, W in (('equal', None), ('inv_sqrt_h', 1 / np.sqrt(HS))):
        r[nm] = {m: round(float(es(v, Y, W, mask=mk).mean()), 2) for m, v in S.items()}
    E = {m: es(v, Y, mask=mk) for m, v in S.items()}
    r['B4b_minus_B5c'] = round(float((E['B4b_hgb_paths'] - E['B5c_kin_warp_strat']).mean()), 2)
    r['B4b_minus_B5c_se'] = round(float((E['B4b_hgb_paths'] - E['B5c_kin_warp_strat']).std(ddof=1) / np.sqrt(n)), 2)
    r['B3_minus_B4b'] = round(float((E['B3_knn_no_crew'] - E['B4b_hgb_paths']).mean()), 2)
    r['B3_minus_B4b_se'] = round(float((E['B3_knn_no_crew'] - E['B4b_hgb_paths']).std(ddof=1) / np.sqrt(n)), 2)
    if k == 'aug':  # pre-registered weighting rule, on train data only
        rule = {}
        d2 = ((S['B4b_hgb_paths'] - Y[:, None]) ** 2).sum(3).mean((0, 1)); share = d2 / d2.sum(); rule['share_equal'] = share.round(3).tolist()
        rule['S_16_24'] = round(float(share[4:].sum()), 3)
        sh = np.sqrt(((Yf - X0f[:, None]) ** 2).sum(2).mean(0)); rule['s_h_B0_train_km'] = sh.round(2).tolist()
        for nm, w in (('inv_sqrt_h', 1 / np.sqrt(HS)), ('inv_s_h', 1 / sh)):
            dd = d2 * w ** 2; rule[f'share_{nm}'] = (dd / dd.sum()).round(3).tolist(); rule[f'max_share_{nm}'] = round(float((dd / dd.sum()).max()), 3)
        rule['decision'] = 'equal' if rule['S_16_24'] <= 0.75 else min(('inv_sqrt_h', 'inv_s_h'), key=lambda z: rule[f'max_share_{z}'])
        res['weighting_rule'] = rule; log(rule)
    res[k] = r; log(k, r)
json.dump(res, open(E5 / 'r5_drift.json', 'w'), indent=1); log('done')
