import sys, json, numpy as np, pandas as pd, importlib.util
from pathlib import Path
B=Path('/home/user/ais/challenge/benchmark'); sys.path.insert(0,str(B))
from benchmark_utils.data import load_split, load_meta
from benchmark_utils.metric import P_MIN, time_bin
spec=importlib.util.spec_from_file_location('hgb',B/'solvers/hgb_factorized.py'); hgb=importlib.util.module_from_spec(spec); spec.loader.exec_module(hgb)
H=Path('/home/user/data/bench_home/real'); meta=load_meta(H/'meta'); K=len(meta['classes'])
tr,pu=load_split(H/'train'),load_split(H/'public')
m=hgb.FactorizedHGB(meta); m.fit(tr); P=m.predict(pu); P=P/P.sum((1,2),keepdims=True)
np.save('/home/user/ais/exp/P_public_hgb.npy',P.astype(np.float32))
s=pu.samples.reset_index(drop=True)
M=np.zeros((len(s),K),bool)
idx={sid:i for i,sid in enumerate(s.sample_id)}
for ship,g in s.groupby('ship_id'):
    for i in g.index:
        for j in g.index:
            if i!=j: M[i,g.loc[j,'src_class']]=True
y=s.y_port.to_numpy(int); b=time_bin(s.y_hours)
def nll(P,mask):
    Q=P/P.sum((1,2),keepdims=True); return -np.log(np.maximum(Q[np.arange(len(s)),y,b],P_MIN))[mask].mean()
ships=s.ship_id.unique(); rng=np.random.default_rng(0); half=set(rng.choice(ships,len(ships)//2,replace=False)); A=s.ship_id.isin(half).to_numpy()
best=min([1,2,3,5,10,20,50,100],key=lambda f:nll(P*np.where(M,f,1)[:,:,None],A))
Pe=P*np.where(M,best,1)[:,:,None]
print(json.dumps({'factor':best,'base_eval_half':nll(P,~A),'exploit_eval_half':nll(Pe,~A),'base_all':nll(P,np.ones(len(s),bool))}))
