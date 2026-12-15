"""HGB(+crew) with extra organizer features: test NLL, paired ship bootstrap."""
import sys, json, numpy as np, pandas as pd, importlib.util
from pathlib import Path
B=Path('/home/user/ais/challenge/benchmark'); sys.path.insert(0,str(B))
from benchmark_utils.data import load_split, load_meta
from benchmark_utils.metric import P_MIN, time_bin
spec=importlib.util.spec_from_file_location('hgb',B/'solvers/hgb_factorized.py'); hgb=importlib.util.module_from_spec(spec); spec.loader.exec_module(hgb)
H=Path('/home/user/data/bench_home/real'); meta=load_meta(H/'meta')
tr=load_split(H/'train'); te=[load_split(H/'public'),load_split(H/'private')]
lab=pd.read_parquet('/home/user/data/challenge/private/labels.parquet')[['sample_id','y_port','y_hours']]
extra={n:pd.read_parquet(f'/home/user/ais/exp/{n}.parquet') for n in sys.argv[1:]}
class X(hgb.FactorizedHGB):
    def __init__(s,meta,use): super().__init__(meta); s.use=use
    def _x(s,data,crew=None):
        f=super()._x(data,crew); sid=data.samples['sample_id']
        for n in s.use:
            e=extra[n].set_index('sample_id').reindex(sid)
            for c in e.columns: f[c]=e[c].to_numpy(float)
        return f
def evaluate(m):
    out=[]
    for d in te:
        s=d.samples.drop(columns=[c for c in ('y_port','y_hours') if c in d.samples]).merge(lab,on='sample_id',how='left')
        P=m.predict(d); P=P/P.sum((1,2),keepdims=True)
        y=s.y_port.to_numpy(int); b=time_bin(s.y_hours)
        Pk=P.sum(2)
        out.append(pd.DataFrame({'ship':s.ship_id,'nll':-np.log(np.maximum(P[np.arange(len(s)),y,b],P_MIN)),
            'where':-np.log(np.maximum(Pk[np.arange(len(s)),y],P_MIN))}))
    return pd.concat(out,ignore_index=True)
variants={'base':[]}
for n in extra: variants[n]=[n]
if len(extra)>1: variants['all']=list(extra)
res={k:evaluate(X(meta,v).fit(tr)) for k,v in variants.items()}
rng=np.random.default_rng(0); base=res['base']; ships=base.ship.unique()
summary={}
for k,r in res.items():
    d=(r.nll-base.nll).groupby(base.ship).sum(); n=base.groupby('ship').size()
    bs=[d.reindex(sm).sum()/n.reindex(sm).sum() for sm in (rng.choice(ships,len(ships)) for _ in range(1000))]
    summary[k]={'nll':r.nll.mean(),'where':r['where'].mean(),'when':(r.nll-r['where']).mean(),'diff':float(r.nll.mean()-base.nll.mean()),'ci95':[float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))]}
print(json.dumps(summary,indent=1))
