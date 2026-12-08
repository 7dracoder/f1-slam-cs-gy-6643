import pandas as pd,numpy as np,unicodedata
from scipy.ndimage import uniform_filter1d
from metric import *
tel=pd.read_csv('train_telemetry.csv');t=pd.read_csv('train.csv')
t['track']=t.track.map(lambda s:unicodedata.normalize('NFC',s))
trk=dict(zip(t.clip_id,t.track))
# rho bins
NB=1000
tel['tr']=tel.clip_id.map(trk)
tel=tel.sort_values(['clip_id','t_s'])
sums={k:np.zeros(NB) for k in TR};cnt={k:np.zeros(NB) for k in TR}
g={k:d for k,d in tel.groupby('clip_id')};row=t.set_index('clip_id')
RHO={}
for c,d in g.items():
    k=trk[c];L=TR[k][2];f=d.track_fraction.values;tt=d.t_s.values
    df=np.gradient(f,tt)*L;sp=d.speed_mps.values
    ok=sp>10;rho=np.where(ok,df/np.maximum(sp,1),np.nan)
    b=np.clip((f*NB).astype(int),0,NB-1)
    m=ok&np.isfinite(rho)
    np.add.at(sums[k],b[m],rho[m]);np.add.at(cnt[k],b[m],1);RHO[c]=(b,rho,m)
mean={k:np.where(cnt[k]>0,sums[k]/np.maximum(cnt[k],1),1.0) for k in TR}
print({k:(round(float(np.nanmean(mean[k])),3),round(float(np.nanstd(mean[k])),3)) for k in list(TR)[:5]})
vo=np.load('vo_train.npy',allow_pickle=True).item()
TS=np.array([.25,.35,.45,.55,.65,.75])
def loo(c,k,b,m,sm=5):
    # leave-clip-out rho at bins b
    s=sums[k].copy();n=cnt[k].copy();bb,rho,mm=RHO[c]
    np.subtract.at(s,bb[mm],rho[mm]);np.subtract.at(n,bb[mm],1)
    r=np.where(n>0,s/np.maximum(n,1),1.0);r=uniform_filter1d(r,sm,mode='wrap')
    return r[b]
out=[]
for c,m in vo.items():
    r=row.loc[c];d=g[c];Tt=d.t_s.values[-1];k=r.track;n=len(m)
    Q=np.stack([np.interp(TS*Tt,d.t_s,d.x_m),np.interp(TS*Tt,d.t_s,d.y_m)],1)
    ts=np.arange(n)*.1+.05
    fr=np.interp(ts,d.t_s,d.track_fraction);b=np.clip((fr*NB).astype(int),0,NB-1)
    rho=loo(c,k,b,None)
    v=np.hypot(m[:,0],m[:,1])/.1;s=np.interp(ts,d.t_s,d.speed_mps)
    res=[]
    for sp in (v,v*rho,s,s*rho):
        dist=np.concatenate([[0],np.cumsum(sp*.1)]);tk=np.arange(len(dist))*.1
        dd=np.interp(TS*r.duration_s,tk,dist)/dist[-1]*(r.fraction_end-r.fraction_start)+r.fraction_start
        res.append(s_path(map_xy(k,dd),Q))
    out.append(res)
print('VO, VO*rho, true, true*rho',np.mean(out,0).round(4))
