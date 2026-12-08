import pandas as pd,numpy as np,unicodedata
from scipy.ndimage import uniform_filter1d
from sklearn.ensemble import HistGradientBoostingRegressor as H
from sklearn.model_selection import GroupKFold
from metric import *
tel=pd.read_csv('train_telemetry.csv');t=pd.read_csv('train.csv')
t['track']=t.track.map(lambda s:unicodedata.normalize('NFC',s))
g={k:d for k,d in tel.groupby('clip_id')};row=t.set_index('clip_id')
TS=np.array([.25,.35,.45,.55,.65,.75])
PROF=np.load('prof.npy',allow_pickle=True).item();B=len(next(iter(PROF.values())))
vo=np.load('vo_train.npy',allow_pickle=True).item()
X=[];Y=[];G=[];idx={}
for c,m in vo.items():
    r=row.loc[c];d=g[c];n=len(m);ts=np.arange(n)*.1+.05
    v=np.hypot(m[:,0],m[:,1])/.1;yaw=m[:,2]/.1
    s=np.interp(ts,d.t_s,d.speed_mps);fr=np.interp(ts,d.t_s,d.track_fraction)
    p=np.interp(fr*(B-1),np.arange(B),PROF[r.track])
    f=[v,yaw,np.abs(yaw)]
    for w in (3,7,15,31):f.append(uniform_filter1d(v,w,mode='nearest'))
    f+= [uniform_filter1d(p,5,mode='nearest'),p,np.full(n,v.mean()),np.full(n,p.mean()),ts/ts[-1],np.full(n,v.mean()/p.mean())]
    o=sum(len(x) for x in X);idx[c]=(o,o+n)
    X.append(np.stack(f,1));Y.append(s);G+=[c]*n
Xc=np.concatenate(X);Yc=np.concatenate(Y);G=np.array(G)
print(Xc.shape)
P=np.zeros_like(Yc)
for tr,te in GroupKFold(5).split(Xc,Yc,G):
    mdl=H(max_iter=300,learning_rate=0.08).fit(Xc[tr],Yc[tr]);P[te]=mdl.predict(Xc[te])
print('rel err raw',np.mean(np.abs(Xc[:,0]-Yc)/Yc.clip(5)),'refined',np.mean(np.abs(P-Yc)/Yc.clip(5)))
def score(speedfn):
    out=[]
    for c,m in vo.items():
        r=row.loc[c];d=g[c];Tt=d.t_s.values[-1];k=r.track;n=len(m)
        Q=np.stack([np.interp(TS*Tt,d.t_s,d.x_m),np.interp(TS*Tt,d.t_s,d.y_m)],1)
        a,b=idx[c];sp=speedfn(a,b)
        dist=np.concatenate([[0],np.cumsum(sp*.1)]);tk=np.arange(len(dist))*.1
        dd=np.interp(TS*r.duration_s,tk,dist)/dist[-1]*(r.fraction_end-r.fraction_start)+r.fraction_start
        out.append(s_path(map_xy(k,dd),Q))
    return np.mean(out)
print('raw VO',score(lambda a,b:Xc[a:b,0]),'refined',score(lambda a,b:P[a:b]),'true',score(lambda a,b:Yc[a:b]))
