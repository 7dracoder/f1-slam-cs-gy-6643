import pandas as pd,numpy as np,unicodedata,warnings;warnings.filterwarnings('ignore')
from metric import *
tel=pd.read_csv('train_telemetry.csv');t=pd.read_csv('train.csv')
t['track']=t.track.map(lambda s:unicodedata.normalize('NFC',s))
g={k:d for k,d in tel.groupby('clip_id')}
TS=np.array([.25,.35,.45,.55,.65,.75]);out=[]
for _,r in t.sample(800,random_state=0).iterrows():
    d=g[r.clip_id];tt=d.t_s.values;T=tt[-1];k=r.track
    Q=np.stack([np.interp(TS*T,tt,d.x_m),np.interp(TS*T,tt,d.y_m)],1)
    arc=np.concatenate([[0],np.cumsum(np.hypot(np.diff(d.x_m),np.diff(d.y_m)))])
    fr=d.track_fraction.values;fs,fe=fr[0],fr[-1]
    a=np.interp(TS*T,tt,arc)/arc[-1]*(fe-fs)+fs
    # fraction progress at the true times
    f_true=np.interp(TS*T,tt,fr)
    # nearest-point projection of Q onto the map in global frame? unknown transform; skip
    out.append([s_path(map_xy(k,a),Q),s_path(map_xy(k,f_true),Q),np.abs(a-f_true).mean()*TR[k][2]])
print(np.mean(out,0).round(4),'[arc-shape, true frac, mean abs frac diff m]')
