import pandas as pd,numpy as np,unicodedata,warnings;warnings.filterwarnings('ignore')
from metric import *
from fuse import vo_path
tel=pd.read_csv('train_telemetry.csv');g={k:d for k,d in tel.groupby('clip_id')}
t=pd.read_csv('train.csv').set_index('clip_id');TS=np.array([.25,.35,.45,.55,.65,.75])
R=pd.read_pickle('sim_R3.pkl').set_index('clip_id')
vo=np.load('vo_train.npy',allow_pickle=True).item()
res=[]
for c,r in R.iterrows():
    tr=t.loc[c];k=unicodedata.normalize('NFC',tr.track)
    if k!=r.track or k in ('2025_british','2025_hungarian','2025_spanish'):continue
    d=g[c];Tt=d.t_s.values[-1]
    Q=np.stack([np.interp(TS*Tt,d.t_s,d.x_m),np.interp(TS*Tt,d.t_s,d.y_m)],1)
    V=vo_path(vo[c],tr.duration_s);M=map_xy(k,np.clip(r.fts,0,1))
    Mt=map_xy(k,np.interp(TS*Tt,d.t_s,d.track_fraction))
    row=[s_path(V,Q),s_path(M,Q)]
    for w in (.3,.5,.7):row.append(s_path((1-w)*M+w*umeyama(V,M),Q))
    row.append(s_path(.5*Mt+.5*umeyama(V,Mt),Q))
    res.append(row)
print(np.mean(res,0).round(4),'[VO, map(pred), blend.3,.5,.7, blend.5 on true-frac map]')
