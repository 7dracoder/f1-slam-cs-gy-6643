import pandas as pd,numpy as np,unicodedata,warnings;warnings.filterwarnings('ignore')
from scipy.ndimage import uniform_filter1d,gaussian_filter1d
from metric import *
tel=pd.read_csv('train_telemetry.csv');t=pd.read_csv('train.csv').set_index('clip_id')
g={k:d for k,d in tel.groupby('clip_id')}
vo=np.load('vo_train.npy',allow_pickle=True).item()
TS=np.array([.25,.35,.45,.55,.65,.75])
def run(sig=0,shift=0.0,src='vo'):
    out=[];err=[]
    for c,m in vo.items():
        d=g[c];tt=d.t_s.values;T=tt[-1];r=t.loc[c];k=unicodedata.normalize('NFC',r.track)
        Q=np.stack([np.interp(TS*T,tt,d.x_m),np.interp(TS*T,tt,d.y_m)],1)
        arc=np.concatenate([[0],np.cumsum(np.hypot(np.diff(d.x_m),np.diff(d.y_m)))])
        if src=='vo':
            st=np.hypot(m[:,0],m[:,1])
        else:
            tk=np.arange(len(m)+1)*.1;st=np.diff(np.interp(tk,tt,arc))
        if sig:st=gaussian_filter1d(st,sig,mode='nearest')
        dist=np.concatenate([[0],np.cumsum(st)]);tk=np.arange(len(dist))*.1+shift
        dd=np.interp(TS*T,tk,dist);dE=np.interp(T,tk,dist,right=None)
        # extrapolate end
        if T>tk[-1]:dE=dist[-1]+(T-tk[-1])*st[-1]/.1
        dE=max(dE,dd[-1]+1e-3)
        fs,fe=r.fraction_start,r.fraction_end
        a=fs+dd/dE*(fe-fs)
        out.append(s_path(map_xy(k,a),Q));err.append(np.abs(dd/dE*arc[-1]-np.interp(TS*T,tt,arc)).mean())
    return np.mean(out),np.mean(err)
for args in [dict(src='tel'),dict(),dict(sig=1),dict(sig=2),dict(sig=4),dict(shift=0.05),dict(shift=-0.05),dict(shift=0.1)]:
    print(args,np.round(run(**args),4))
