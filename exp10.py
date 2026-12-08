import pandas as pd,numpy as np,unicodedata,warnings;warnings.filterwarnings('ignore')
from metric import *
tel=pd.read_csv('train_telemetry.csv');t=pd.read_csv('train.csv')
t['track']=t.track.map(lambda s:unicodedata.normalize('NFC',s))
g={k:(d.t_s.values,d.track_fraction.values,d.x_m.values,d.y_m.values) for k,d in tel.groupby('clip_id')}
TS=np.array([.25,.35,.45,.55,.65,.75]);out=[]
bytrk={k:d for k,d in t.groupby('track')}
for _,r in t.sample(600,random_state=1).iterrows():
    tt,fr,x,y=g[r.clip_id];T=tt[-1];k=r.track
    Q=np.stack([np.interp(TS*T,tt,x),np.interp(TS*T,tt,y)],1)
    fs,fe=fr[0],fr[-1]
    D=bytrk[k];D=D[(D.fraction_start<=fs)&(D.fraction_end>=fe)&(D.clip_id!=r.clip_id)]
    D=D[D.fraction_end-D.fraction_start<0.5]
    if len(D)==0:continue
    shapes=[]
    for c2 in D.clip_id[:30]:
        t2,f2,_,_=g[c2];a=np.interp(fs,f2,t2);b=np.interp(fe,f2,t2)
        if b-a<0.5*T or b-a>1.5*T:continue
        # time-warp linearly: query time s*T -> a+(b-a)*s
        shapes.append(np.interp(a+(b-a)*TS,t2,f2))
    if not shapes:continue
    S=np.array(shapes);lin=fs+(fe-fs)*TS
    out.append([s_path(map_xy(k,S[0]),Q),s_path(map_xy(k,np.median(S,0)),Q),s_path(map_xy(k,lin),Q),len(S)])
o=np.array(out);print(len(o),o.mean(0).round(4),'[one other lap, median of laps, linear, n]')
