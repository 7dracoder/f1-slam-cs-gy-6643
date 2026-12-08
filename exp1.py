import pandas as pd,numpy as np,unicodedata
from metric import *
tel=pd.read_csv('train_telemetry.csv');t=pd.read_csv('train.csv')
t['track']=t.track.map(lambda s:unicodedata.normalize('NFC',s))
g={k:d for k,d in tel.groupby('clip_id')};row=t.set_index('clip_id')
TS=np.array([.25,.35,.45,.55,.65,.75]);B=2000
PROF=np.load('prof.npy',allow_pickle=True).item()
PHI={k:np.concatenate([[0],np.cumsum((TR[k][2]/B)/v)]) for k,v in PROF.items()};FB=np.linspace(0,1,B+1)
def run(vof):
    vo=np.load(vof,allow_pickle=True).item();out=[]
    for c,m in vo.items():
        r=row.loc[c];d=g[c];Tt=d.t_s.values[-1];T=r.duration_s;k=r.track
        Q=np.stack([np.interp(TS*Tt,d.t_s,d.x_m),np.interp(TS*Tt,d.t_s,d.y_m)],1)
        L=TR[k][2];fs,fe=r.fraction_start,r.fraction_end
        dist=np.concatenate([[0],np.cumsum(np.hypot(m[:,0],m[:,1]))]);tk=np.arange(len(dist))*0.1
        dd=np.interp(TS*T,tk,dist);dd=dd/dist[-1]*(fe-fs)*L   # VO shape, true span
        fv=fs+dd/L
        fl=fs+(fe-fs)*TS
        # PROF: time-warp
        a=np.interp(fs,FB,PHI[k]);b=np.interp(fe,FB,PHI[k])
        fp=np.interp(a+(b-a)*TS,PHI[k],FB)
        sc=[s_path(map_xy(k,x),Q) for x in (fl,fv,fp,(fv+fp)/2)]
        out.append(sc)
    return np.array(out).mean(0)
import sys
for f in sys.argv[1:]:print(f,run(f).round(4),'[linear, VOdist, PROF, avg]')
