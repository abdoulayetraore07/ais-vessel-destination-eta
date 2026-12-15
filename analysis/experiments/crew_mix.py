import sys, json, re, time
import numpy as np, pandas as pd
from pathlib import Path
B = Path('/home/user/ais/challenge/benchmark'); sys.path.insert(0, str(B)); sys.path.insert(0, str(B/'solvers'))
from benchmark_utils.data import load_split, load_meta
from benchmark_utils.metric import P_MIN, time_bin, all_scores
from benchmark_utils.baselines import bin_probs_lognormal, joint_counts
import importlib.util
spec = importlib.util.spec_from_file_location('hgb', B/'solvers/hgb_factorized.py'); hgb = importlib.util.module_from_spec(spec); spec.loader.exec_module(hgb)
H = Path('/home/user/data/bench_home/real'); C = Path('/home/user/data/challenge')
meta = load_meta(H/'meta'); K = len(meta['classes'])
tr, pu, pr = load_split(H/'train'), load_split(H/'public'), load_split(H/'private')
lab = pd.read_parquet(C/'private/labels.parquet')
t0=time.time(); m = hgb.FactorizedHGB(meta); m.fit(tr); print('fit', time.time()-t0, flush=True)
def lab_df(data, is_priv):
    s = data.samples[['sample_id','ship_id']].copy()
    if is_priv: s = s.merge(lab[['sample_id','y_port','y_hours']], on='sample_id', how='left')
    else: s['y_port']=data.samples['y_port'].values; s['y_hours']=data.samples['y_hours'].values
    return s
te = {'public': (pu, lab_df(pu, False)), 'private': (pr, lab_df(pr, True))}
Pm = {k: m.predict(v[0]) for k, v in te.items()}
# crew forecast (same as analysis/crew_reference.py, params from its fit)
def norm(s):
    s=(s or '').upper(); s=s.split('>')[-1]; return re.sub(r'[^A-Z]','',s)
def crew(split, df):
    c = pd.read_parquet(C/'reference'/f'crew_{split}.parquet'); d = df.merge(c, on='sample_id', how='left')
    d['key']=d['destination'].map(norm)
    eta=pd.to_datetime(d['eta'],format='%d/%m/%Y %H:%M:%S',errors='coerce',utc=True)
    d['eta_h']=((eta-pd.Timestamp('1970-01-01',tz='UTC')).dt.total_seconds()-d['t_cut'])/3600
    d.loc[eta.isna()|(d['eta_h']<=0)|(d['eta_h']>240),'eta_h']=np.nan
    return d
trs = tr.samples[['sample_id','ship_id','y_port','y_hours']]
ctr = crew('train', trs)
a,sig,w = json.load(open(C/'crew_reference_scores.json'))['params']
Cn = joint_counts(trs, K)+0.5; prior_k=Cn.sum(1)/Cn.sum(); when_k=Cn/Cn.sum(1,keepdims=True)
tab = ctr.groupby(['key','y_port']).size().unstack(fill_value=0).reindex(columns=range(K),fill_value=0)
def fc(d):
    cnt=tab.reindex(d['key']).fillna(0).to_numpy(); Pk=(cnt+a*prior_k)/(cnt.sum(1,keepdims=True)+a)
    P=Pk[:,:,None]*when_k[None]; has=d['eta_h'].notna().to_numpy()&(cnt.sum(1)>0)
    if has.any():
        tb=bin_probs_lognormal(np.log(d['eta_h'].to_numpy()[has]),sig); P[has]=Pk[has,:,None]*((1-w)*when_k[None]+w*tb[:,None,:])
    return P
Pc = {k: fc(crew('test', v[1])) for k, v in te.items()}
def nll(df,P):
    P=P/P.sum((1,2),keepdims=True); return -np.log(np.maximum(P[np.arange(len(df)),df['y_port'].to_numpy(int),time_bin(df['y_hours'])],P_MIN)).mean()
res={}
for k,(d,df) in te.items(): res[k]={'model':nll(df,Pm[k]),'crew':nll(df,Pc[k])}
lin=lambda k,x: x*Pm[k]+(1-x)*Pc[k]
def geo(k,x,y):
    L=x*np.log(np.maximum(Pm[k],1e-9))+y*np.log(np.maximum(Pc[k],1e-9)); L-=L.max((1,2),keepdims=True); return np.exp(L)
dp=te['public'][1]; dv=te['private'][1]
xl=min(np.linspace(0,1,21),key=lambda x:nll(dp,lin('public',x)))
xg=min(((x,y) for x in np.linspace(0,1.5,16) for y in np.linspace(0,1.5,16) if x+y>0),key=lambda p:nll(dp,geo('public',*p)))
res['tuned_on_public']={'lin_w':float(xl),'geo':[float(v) for v in xg]}
res['private_mix']={'linear':nll(dv,lin('private',xl)),'geometric':nll(dv,geo('private',*xg))}
# where/when split for geometric on private
Pg=geo('private',*xg); Pg=Pg/Pg.sum((1,2),keepdims=True)
res['private_geo_scores']={k:float(v) for k,v in all_scores(dv,Pg,'p').items()}
res['private_model_scores']={k:float(v) for k,v in all_scores(dv,Pm['private']/Pm['private'].sum((1,2),keepdims=True),'p').items()}
print(json.dumps(res,indent=1,default=float))
