"""Round 5: the reviewers' checks on the public / private test sets."""
import json, time, numpy as np, pandas as pd, polars as pl
from global_land_mask import globe
from r5_common import *
t00 = time.time(); log = lambda *a: print(f'[{time.time()-t00:6.0f}s]', *a, flush=True)
tr, te, npub, meta = load_all(); cls = meta['classes']; n = len(te.samples)
X0tr, Ytr, Gtr, Ftr_, _ = targets('train', tr.samples.sample_id)
X0, Y, G, FZ, tcut = targets('test', te.samples.sample_id)
day = (tcut // 86400).astype(int); pu, pr = np.arange(npub), np.arange(npub, n)
reg = pl.read_parquet('/home/user/data/work/keys_test.parquet').to_pandas().set_index('sample_id').loc[te.samples.sample_id, 'region'].to_numpy()
Ktr, _, _ = kin(tr, X0tr); K, sog, cog = kin(te, X0)
lo, hi = np.nanmin(Ytr.reshape(-1, 2), 0), np.nanmax(Ytr.reshape(-1, 2), 0)
dr = dead_reckoning(X0, sog, cog, lo, hi)
yc, yb = tr.samples.y_port.to_numpy(int), tbin(tr.samples.y_hours.to_numpy())
lib = Library(X0tr, Ktr, Ytr, yc, yb)
res = {}
# ---------- tau for the warp, chosen on TRAIN only (true port/bin, other ship) ----------
rg = np.random.default_rng(1); sub = rg.choice(len(X0tr), 6000, replace=False); ship = tr.samples.ship_id.to_numpy()
taus = [0.5, 1, 2, 4, 8, 16, np.inf]; err = {}
for match in ('pos', 'kin'):
    for tau in taus:
        e = []
        for i in sub:
            t = lib.cands((yc[i], yb[i]))
            q = (t[0] if match == 'pos' else t[1]).query(X0tr[i] if match == 'pos' else Ktr[i], 6)[1]
            jj = [t[2][j] for j in q if j < len(t[2]) and ship[t[2][j]] != ship[i]]
            if not jj: continue
            j = jj[0]; dec = np.exp(-HS / tau)[:, None] if np.isfinite(tau) else 1.0
            pth = Ytr[j] + dec * (X0tr[i] - X0tr[j]); e.append(np.linalg.norm((pth - Ytr[i]).ravel()))
        err[f'{match}_tau{tau}'] = round(float(np.mean(e)), 2)
res['tau_selection_train_oracle_keys'] = err
best = min((v, k) for k, v in err.items() if k.startswith('kin'))[1]; TAU = float(best.split('tau')[1]); log('tau', err, TAU)
# ---------- tables ----------
Pu = np.load('/home/user/ais/exp4/active_preds_crewonly.npz')['Pu'].astype(float); Pu /= Pu.sum((1, 2), keepdims=True)
try: Pnc = np.load(E5 / 'P_nocrew.npy')
except FileNotFoundError:
    Pnc = hgb_table(no_crew(tr), no_crew(te), meta); np.save(E5 / 'P_nocrew.npy', Pnc)
Pmix = 0.9 * Pu + 0.1 * Pnc; log('tables ok')
# ---------- scenarios ----------
M = 25; S = {}
S['B0_static'] = np.repeat(np.repeat(X0[:, None, None], 6, 2), M, 1)
S['B1_dead_reckoning'] = np.repeat(dr[:, None], M, 1)
Ftr, Fte = feats(tr, tr, cls), feats(tr, te, cls)
S['B2_hgb_deterministic'] = np.repeat(hgb_det(Ftr, Ytr, X0tr, Fte, X0)[:, None], M, 1)
_, nb = cKDTree(Ktr).query(K, M); S['B3_knn_no_crew'] = X0[:, None, None, :] + (Ytr[nb] - X0tr[nb][:, :, None, :])
fb = np.repeat(dr[:, None], M, 1)
def gen(P, seed, M=25, strat=False, match='pos', tau=np.inf):
    cs, bs = sample_keys(P, M, np.random.default_rng(seed), strat)
    return lib.paths(cs, bs, X0, K, np.repeat(dr[:, None], M, 1), match, tau)
S['B4b_hgb_paths'] = gen(Pu, 0)
S['B5a_kin_match'] = gen(Pu, 0, match='kin')
S['B5b_kin_warp'] = gen(Pu, 0, match='kin', tau=TAU)
S['B5c_kin_warp_strat'] = gen(Pu, 0, strat=True, match='kin', tau=TAU)
S['B5d_full'] = gen(Pmix, 0, strat=True, match='kin', tau=TAU)
log('scenarios ok')
E = {k: es(v, Y) for k, v in S.items()}
res['ES'] = {k: [round(float(e[pu].mean()), 2), round(float(e[pr].mean()), 2)] for k, e in E.items()}
res['B4b_minus_model'] = {k: {'public': paired(E['B4b_hgb_paths'] - E[k], day, pu), 'private': paired(E['B4b_hgb_paths'] - E[k], day, pr)}
                          for k in E if k.startswith('B5') or k == 'B3_knn_no_crew'}
log('ES', res['ES'])
# ---------- 1. horizons: per-horizon ES, squared-norm share, short / long ----------
EH = {k: es_h(v, Y) for k, v in S.items()}
res['ES_per_horizon_private'] = {k: e[pr].mean(0).round(2).tolist() for k, e in EH.items()}
res['ES_per_horizon_public'] = {k: e[pu].mean(0).round(2).tolist() for k, e in EH.items()}
for k in ('B4b_hgb_paths', 'B5d_full', 'B2_hgb_deterministic'):
    d2 = ((S[k] - Y[:, None]) ** 2).sum(3).mean((0, 1)); res.setdefault('sq_norm_share_test', {})[k] = (d2 / d2.sum()).round(3).tolist()
gap_share = {}
for a in ('B2_hgb_deterministic', 'B3_knn_no_crew', 'B5d_full'):
    d = (EH[a] - EH['B4b_hgb_paths'])[pr].mean(0); gap_share[f'{a}_minus_B4b_per_h_private'] = d.round(2).tolist()
res['between_model_gap_by_horizon'] = gap_share
res['ES_short_long'] = {k: {'short_1_2_4': [round(float(es(v[:, :, :3], Y[:, :3])[i].mean()), 2) for i in (pu, pr)],
                            'long_8_16_24': [round(float(es(v[:, :, 3:], Y[:, 3:])[i].mean()), 2) for i in (pu, pr)],
                            'w_1_over_sqrt_h': [round(float(es(v, Y, 1 / np.sqrt(HS))[i].mean()), 2) for i in (pu, pr)]} for k, v in S.items()}
# ---------- 2. frozen labels (arrived), port vs exit gate ----------
kind = cls.kind.to_numpy(); yport = te.samples.y_port.to_numpy(int); isgate = kind[yport] != 'berth'
res['frozen_by_h'] = {'all': FZ.mean(0).round(3).tolist(), 'at_berth': (FZ & ~isgate[:, None]).mean(0).round(3).tolist(),
                      'at_exit_gate': (FZ & isgate[:, None]).mean(0).round(3).tolist(), 'share_dest_exit_gate': round(float(isgate.mean()), 3)}
# ---------- 3. label quality: AIS gaps around each label ----------
cats = [(0, 900), (900, 1800), (1800, 3600), (3600, 7200), (7200, 1e12)]; names = ['<15min', '15-30', '30-60', '1-2h', '>2h']
lab = ~FZ  # frozen labels are the berth / gate position, not interpolated at sea
res['gap_share_per_h_unfrozen'] = {nm: [round(float(((G[:, j] >= a) & (G[:, j] < b) & lab[:, j]).sum() / max(lab[:, j].sum(), 1)), 4) for j in range(6)] for (a, b), nm in zip(cats, names)}
res['gap_share_all_labels'] = {nm: round(float(((G >= a) & (G < b)).mean()), 4) for (a, b), nm in zip(cats, names)}
lat, lon = unkm(Y[..., 0], Y[..., 1]); land = globe.is_land(lat, lon)
pts = tr.points.sample(200000, random_state=0); moving = pts.sog.to_numpy() > 5
res['land_mask_false_positive_moving_pings'] = round(float(globe.is_land(pts.lat.to_numpy()[moving], pts.lon.to_numpy()[moving]).mean()), 4)
res['truth_on_land'] = {nm: round(float(land[(G >= a) & (G < b) & lab].mean()), 4) if ((G >= a) & (G < b) & lab).any() else None for (a, b), nm in zip(cats, names)}
res['truth_on_land_frozen'] = round(float(land[FZ].mean()), 4)
for k in ('B2_hgb_deterministic', 'B3_knn_no_crew', 'B4b_hgb_paths', 'B5d_full'):
    la, lo_ = unkm(S[k][..., 0], S[k][..., 1]); res.setdefault('scenario_points_on_land', {})[k] = round(float(globe.is_land(la, lo_).mean()), 4)
res['scenario_points_on_land']['B4a_straight_line_r4'] = 'see round 4'
for thr, nm in ((3600, 'mask_gap_gt_1h'), (7200, 'mask_gap_gt_2h')):
    mk = ~(G > thr); res.setdefault('rank_on_good_labels', {})[nm] = {k: [round(float(es(v, Y, mask=mk)[i].mean()), 2) for i in (pu, pr)] for k, v in S.items()}
    res['rank_on_good_labels'][nm + '_B4b_minus_B5d'] = {s_: paired(es(S['B4b_hgb_paths'], Y, mask=mk) - es(S['B5d_full'], Y, mask=mk), day, i) for s_, i in (('public', pu), ('private', pr))}
bad = (G > 3600).any(1)
res['ships_with_gap_gt_1h'] = round(float(bad.mean()), 4)
res['B4b_minus_B5d_on_ships_with_gap'] = {s_: paired(E['B4b_hgb_paths'] - E['B5d_full'], day, i[bad[i]]) for s_, i in (('public', pu), ('private', pr))}
res['B4b_minus_B5d_on_ships_without_gap'] = {s_: paired(E['B4b_hgb_paths'] - E['B5d_full'], day, i[~bad[i]]) for s_, i in (('public', pu), ('private', pr))}
log('labels ok')
# ---------- 4. dependence: permutation across horizons + variogram score ----------
rgp = np.random.default_rng(7)
for k in ('B4b_hgb_paths', 'B5d_full', 'B3_knn_no_crew'):
    X = S[k]; Xp = X.copy()
    for j in range(6): Xp[:, :, j] = X[np.arange(n)[:, None], rgp.permuted(np.tile(np.arange(M), (n, 1)), axis=1), j]
    res.setdefault('permutation', {})[k] = {'dES': {s_: paired(es(Xp, Y) - E[k], day, i) for s_, i in (('public', pu), ('private', pr))},
                                            'dVS': {s_: paired(vs(Xp, Y) - vs(X, Y), day, i) for s_, i in (('public', pu), ('private', pr))}}
res['VS_p05'] = {k: [round(float(vs(v, Y)[i].mean()), 2) for i in (pu, pr)] for k, v in S.items()}
log('dependence ok')
# ---------- 5. scenario count: 25 / 50 / 75 / 100, Monte Carlo noise ----------
big = {'B4b': gen(Pu, 100, M=100), 'B5d': gen(Pmix, 100, M=100, strat=True, match='kin', tau=TAU)}
for k, X in big.items():
    res.setdefault('ES_vs_M', {})[k] = {m: [round(float(es(X[:, :m], Y)[i].mean()), 2) for i in (pu, pr)] for m in (25, 50, 75, 100)}
seeds = {'B4b': [es(gen(Pu, s), Y) for s in range(20)], 'B5d': [es(gen(Pmix, s, strat=True, match='kin', tau=TAU), Y) for s in range(20)]}
for nm, i in (('public', pu), ('private', pr)):
    a = np.array([e[i].mean() for e in seeds['B4b']]); b = np.array([e[i].mean() for e in seeds['B5d']])
    res.setdefault('seed_noise_M25', {})[nm] = {'B4b_mean_sd': [round(a.mean(), 2), round(a.std(ddof=1), 3)], 'B5d_mean_sd': [round(b.mean(), 2), round(b.std(ddof=1), 3)],
                                               'gap_B4b_minus_B5d': round(float(a.mean() - b.mean()), 2), 'order_kept_in_pairs': int(((a[:, None] - b[None, :]) > 0).mean() * 100)}
log('M ok')
# ---------- 6. calibration: multivariate (average) rank per horizon ----------
def central_rank(X, y):
    P_ = np.concatenate([X, y[:, None]], 1); D = np.linalg.norm(P_[:, :, None] - P_[:, None], axis=3).mean(2)
    r = (D[:, :-1] < D[:, -1:]).sum(1) + np.random.default_rng(3).random(len(y)) * ((D[:, :-1] == D[:, -1:]).sum(1) + 1)
    return r / (X.shape[1] + 1)  # 0 = most central
for k in ('B3_knn_no_crew', 'B4b_hgb_paths', 'B5d_full'):
    cov = {}
    for a in (0.5, 0.8, 0.9):
        cov[a] = [round(float((central_rank(S[k][:, :, j], Y[:, j]) <= a).mean()), 3) for j in range(6)]
    res.setdefault('coverage_central_region_by_h', {})[k] = cov
# ---------- 7. seen vs new ships ----------
for k in ('B2_hgb_deterministic', 'B3_knn_no_crew', 'B4b_hgb_paths', 'B5d_full'):
    res.setdefault('ES_seen_A_new_B', {})[k] = {r_: [round(float(E[k][i][reg[i] == r_].mean()), 2) for i in (pu, pr)] for r_ in ('A', 'B')}
res['n_A_B'] = {r_: [int((reg[i] == r_).sum()) for i in (pu, pr)] for r_ in ('A', 'B')}
json.dump(res, open(E5 / 'r5_main.json', 'w'), indent=1, default=float); np.savez_compressed(E5 / 'r5_scen.npz', **{k: v.astype(np.float32) for k, v in S.items()})
log('done')
