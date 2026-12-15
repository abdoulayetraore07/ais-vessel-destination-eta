"""Leak-free forecast weather per sample: latest 00z ECMWF run published
before the cut (run + 8 h), at the ship's last position: wind speed and
significant wave height now and their max over the next 24 h."""
import numpy as np, polars as pl, pandas as pd, datetime as dt, sys
from pathlib import Path
sys.path.insert(0,'/home/user/ais/challenge/benchmark')
from benchmark_utils.data import load_split
W=Path('/home/user/data/work'); E=Path('/home/user/data/ecmwf'); H=Path('/home/user/data/bench_home/real')
keys=pd.concat([pd.read_parquet(W/f'keys_{s}.parquet')[['sample_id','t_cut']] for s in ('train','test')])
last=[]
for sp in ('train','public','private'):
    d=load_split(H/sp); l=d.last_point(); last.append(pd.DataFrame({'sample_id':d.samples.sample_id.values,'lat':l.lat.values,'lon':l.lon.values}))
last=pd.concat(last).merge(keys,on='sample_id')
cache={}
def grid(day):
    if day not in cache:
        f=E/f'{day}.npz'; cache[day]=np.load(f) if f.exists() else None
    return cache[day]
STEPS=[0,12,24,36,48]
rows=[]
for sid,la,lo,tc in last[['sample_id','lat','lon','t_cut']].itertuples(index=False):
    t=dt.datetime.fromtimestamp(int(tc),dt.UTC).replace(tzinfo=None)
    day=t.date() if t.hour>=8 else t.date()-dt.timedelta(days=1)
    g=grid(day)
    if g is None: rows.append((sid,)+(np.nan,)*5); continue
    lead=(t-dt.datetime.combine(day,dt.time()))/dt.timedelta(hours=1)
    i=np.abs(g['lat']-la).argmin(); j=np.abs(g['lon']-lo).argmin()
    ws=np.array([np.hypot(g[f'10u_{s}'][i,j],g[f'10v_{s}'][i,j]) for s in STEPS])
    sw=np.array([g[f'swh_{s}'][i,j] for s in STEPS],float)
    sw[sw>100]=np.nan  # land / missing
    st=np.array(STEPS); now=np.abs(st-lead).argmin(); nxt=(st>=lead-6)&(st<=lead+24)
    rows.append((sid,ws[now],np.nanmax(ws[nxt]) if nxt.any() else np.nan,sw[now],np.nanmax(sw[nxt]) if nxt.any() and np.isfinite(sw[nxt]).any() else np.nan,lead))
pd.DataFrame(rows,columns=['sample_id','wx_wind','wx_wind24','wx_swh','wx_swh24','wx_lead']).to_parquet('/home/user/ais/exp/weather.parquet')
print('done',len(rows))
