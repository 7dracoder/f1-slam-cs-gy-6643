import pandas as pd,numpy as np,unicodedata,warnings;warnings.filterwarnings('ignore')
from sklearn.isotonic import IsotonicRegression
from metric import *
tel=pd.read_csv('train_telemetry.csv');t=pd.read_csv('train.csv').set_index('clip_id')
g={k:d for k,d in tel.groupby('clip_id')}
vo=np.load('vo_train.npy',allow_pickle=True).item()
TS=np.array([.25,.35,.45,.55,.65,.75])
X=[];Y=[]
data={}
for c,m in vo.items():
    d=g[c];tt=d.t_s.values
    arc=np.concatenate([[0],np.cumsum(np.hypot(np.diff(d.x_m),np.diff(d.y_m)))])
    tk=np.arange(len(m)+1)*.1;tr=np.diff(np.interp(tk,tt,arc));st=np.hypot(m[:,0],m[:,1])
    data[c]=(st,tr);X+=list(st);Y+=list(tr)
X=np.array(X);Y=np.array(Y)
for lo in range(0,11):
    s=(X>=lo)&(X<lo+1)
    if s.sum():print(lo,s.sum(),'true/vo',(Y[s].sum()/X[s].sum()).round(4))
# lag test: correlation of residual with next/prev
cs=list(data)
for lag in (-2,-1,0,1,2):
    e=[];
    for c in cs:
        st,tr=data[c];n=len(st)
        if lag>=0:a,b=st[lag:],tr[:n-lag]
        else:a,b=st[:n+lag],tr[-lag:]
        e.append(np.abs(a-b).mean())
    print('lag',lag,np.mean(e))
