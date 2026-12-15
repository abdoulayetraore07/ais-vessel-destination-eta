"""Traffic around the ship at the cut: snapshot of every class A ship seen
in the 20 minutes before the cut (latest report per ship), summary features
per sample. Organizer-side experiment."""
import numpy as np, polars as pl, sys
from pathlib import Path
W=Path('/home/user/data/work'); C=Path('/home/user/data/compact/pos'); OUT=Path('/home/user/ais/exp')
keys=pl.concat([pl.read_parquet(W/f'keys_{s}.parquet').select('sample_id','mmsi','t_cut') for s in ('train','test')])
keys=keys.with_columns(pl.from_epoch('t_cut',time_unit='s').dt.date().alias('day'))
R=6371.0088
def hav(la1,lo1,la2,lo2):
    la1,lo1,la2,lo2=map(np.radians,(la1,lo1,la2,lo2))
    a=np.sin((la2-la1)/2)**2+np.cos(la1)*np.cos(la2)*np.sin((lo2-lo1)/2)**2
    return 2*R*np.arcsin(np.sqrt(np.minimum(a,1)))
rows=[]
for day,g in keys.group_by('day'):
    day=day[0]; f=C/f'{day}.parquet'
    if not f.exists(): continue
    pos=pl.read_parquet(f).with_columns(pl.col('ts').dt.epoch('s').alias('t')).select('mmsi','t','lat','lon','sog','cog')
    pos=pos.sort('t'); T=pos['t'].to_numpy(); M=pos['mmsi'].to_numpy()
    LA=pos['lat'].to_numpy(); LO=pos['lon'].to_numpy(); S=pos['sog'].to_numpy(); CG=pos['cog'].to_numpy()
    for sid,mmsi,tc in g.select('sample_id','mmsi','t_cut').iter_rows():
        i0,i1=np.searchsorted(T,tc-1200),np.searchsorted(T,tc,side='right')
        m=M[i0:i1]
        if len(m)==0: rows.append((sid,)+(np.nan,)*9); continue
        # latest per ship
        _,last=np.unique(m[::-1],return_index=True); idx=i0+(len(m)-1-last)
        own=M[idx]==mmsi
        if not own.any(): rows.append((sid,)+(np.nan,)*9); continue
        o=idx[own][0]; oth=idx[~own]
        d=hav(LA[o],LO[o],LA[oth],LO[oth]); s=S[oth]; c=CG[oth]
        dc=np.abs((c-CG[o]+180)%360-180)
        n5=(d<5).sum(); n20=(d<20).sum()
        rows.append((sid,n5,n20,((d<5)&(s<0.5)).sum(),((d<20)&(s>3)&(dc<30)).sum(),((d<20)&(s>3)&(dc>150)).sum(),
                     np.nanmean(s[d<20]) if n20 else np.nan, d.min() if len(d) else np.nan,
                     np.nanmean(s[(d<20)&(s>3)&(dc<30)]) if ((d<20)&(s>3)&(dc<30)).any() else np.nan,
                     ((d<2)&(s<0.5)).sum()))
    print(day,len(rows),flush=True)
cols=['sample_id','nb_n5','nb_n20','nb_stop5','nb_same20','nb_opp20','nb_sog20','nb_dmin','nb_same_sog','nb_stop2']
pl.DataFrame(rows,schema=cols,orient='row').write_parquet(OUT/'neighbours.parquet')
print('done')
