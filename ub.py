from metric import *
t=pd.read_csv('train.csv');tel=pd.read_csv('train_telemetry.csv')
t['track']=t.track.map(lambda s:unicodedata.normalize('NFC',s))
g=tel.groupby('clip_id');TS=np.array([.25,.35,.45,.55,.65,.75])
r1=[];r2=[];sp=[]
for i,row in t.sample(1500,random_state=0).iterrows():
    d=g.get_group(row.clip_id);T=d.t_s.values[-1]
    Q=np.stack([np.interp(TS*T,d.t_s,d.x_m),np.interp(TS*T,d.t_s,d.y_m)],1)
    fr=np.interp(TS*T,d.t_s,d.track_fraction)
    r1.append(s_path(map_xy(row.track,fr),Q))
    fl=row.fraction_start+TS*(row.fraction_end-row.fraction_start)
    r2.append(s_path(map_xy(row.track,fl),Q))
    sp.append(s_path(np.stack([TS,0*TS],1),Q))
print('map true-fr',np.mean(r1),'map linear-time',np.mean(r2),'straight',np.mean(sp))
print(t.track.value_counts())
print(t.duration_s.describe())
