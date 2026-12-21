"""Distance error of the local projection (and of UTM 32N) against WGS84 geodesics."""
import json, numpy as np, polars as pl
from pyproj import Geod, Transformer
from r5_common import km, unkm
g = Geod(ellps='WGS84'); t = pl.read_parquet('t5_test.parquet').to_pandas()
rg = np.random.default_rng(0); res = {}
utm = Transformer.from_crs('EPSG:4326', 'EPSG:25832', always_xy=True)
def errs(la1, lo1, la2, lo2):
    _, _, dg = g.inv(lo1, la1, lo2, la2); dg = dg / 1000
    x1, y1 = km(la1, lo1); x2, y2 = km(la2, lo2); dl = np.hypot(x2 - x1, y2 - y1)
    u1 = np.array(utm.transform(lo1, la1)); u2 = np.array(utm.transform(lo2, la2)); du = np.hypot(*(u2 - u1)) / 1000
    ok = dg > 1
    return dict(n=int(ok.sum()), local_rel_err_pct={q: round(float(np.percentile(np.abs(dl[ok] / dg[ok] - 1) * 100, q)), 3) for q in (50, 95, 99, 100)},
                utm32_rel_err_pct={q: round(float(np.percentile(np.abs(du[ok] / dg[ok] - 1) * 100, q)), 3) for q in (50, 95, 99, 100)})
# pairs = start position and truth at +24 h of the same ship (typical forecast distances)
a = t[t.h == 0].set_index('sample_id'); b = t[t.h == 24].set_index('sample_id').loc[a.index]
res['start_to_24h_all'] = errs(a.lat.values, a.lon.values, b.lat.values, b.lon.values)
# pairs of points 10-60 km apart around Bornholm (lat 54.9-55.4, lon 14.6-15.3) and in the far west / north
for nm, (la0, la1_, lo0, lo1_) in {'bornholm': (54.8, 55.5, 14.4, 15.6), 'north_skagen': (57.3, 58.0, 9.5, 11.0), 'west_north_sea': (55.0, 57.0, 6.5, 8.2)}.items():
    la = rg.uniform(la0, la1_, 4000); lo = rg.uniform(lo0, lo1_, 4000); br = rg.uniform(0, 360, 4000); d = rg.uniform(10, 60, 4000) * 1000
    lo2, la2, _ = g.fwd(lo, la, br, d); res[nm] = errs(la, lo, la2, lo2)
res['data_extent'] = {'lat': [float(t.lat.min()), float(t.lat.max())], 'lon': [float(t.lon.min()), float(t.lon.max())]}
json.dump(res, open('r5_proj.json', 'w'), indent=1); print(json.dumps(res, indent=1))
