import numpy as np, pandas as pd, glob, unicodedata
TR={}
for f in glob.glob('tracks/*.csv'):
    d=pd.read_csv(f); n=unicodedata.normalize('NFC',d.track[0])
    xy=d[['x_m','y_m']].values; L=np.sum(np.linalg.norm(np.diff(xy,axis=0),axis=1))
    TR[n]=(d.fraction.values,xy,L)
def umeyama(P,Q):
    # fit s,R,t minimizing |sRP+t-Q|, return fitted
    mp,mq=P.mean(0),Q.mean(0);A=P-mp;B=Q-mq
    U,S,Vt=np.linalg.svd(B.T@A);D=np.eye(2)
    if np.linalg.det(U@Vt)<0:D[1,1]=-1
    R=U@D@Vt;s=(S*np.diag(D)).sum()/max((A**2).sum(),1e-12)
    return s*A@R.T+mq
def path_len(Q):return np.linalg.norm(np.diff(Q,axis=0),axis=1).sum()
def s_path(P,Q):
    F=umeyama(P,Q);rmse=np.sqrt(((F-Q)**2).sum(1).mean())
    return max(0,1-rmse/max(path_len(Q),5)/0.2)
def clip_score(tr_p,fs_p,fe_p,P,tr_t,fs_t,fe_t,Q):
    if tr_p!=tr_t:return 0.
    L=TR[tr_t][2];es=L*abs(fs_p-fs_t);ep=L*abs((fe_p-fs_p)-(fe_t-fs_t))
    return 0.1+0.25*max(0,1-es/100)+0.15*max(0,1-ep/60)+0.5*s_path(P,Q)
def map_xy(track,fr):
    f,xy,_=TR[track];return np.stack([np.interp(fr,f,xy[:,0]),np.interp(fr,f,xy[:,1])],1)
