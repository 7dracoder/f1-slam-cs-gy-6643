import numpy as np,sys
meta=np.load('pairmeta.npy',allow_pickle=True).item();F,TRK,LL=meta['F'],meta['trk'],meta['L']
J=np.load('job_sim.npz',allow_pickle=True)
D=np.zeros(J['nk'].shape,np.float32)
for i in range(4):
    o=np.load(f'/Volumes/T9/f1-work/pair/pairout_job_sim{sys.argv[1] if len(sys.argv)>1 else ""}_{i}.npy',allow_pickle=True).item();D[o['rows']]=o['d']
qc,qk,nc,nk=J['qclip'],J['qk'],J['nclip'],J['nk']
tru=np.array([F[c][k] for c,k in zip(qc,qk)])
nf=np.array([[F[c][k] for c,k in zip(a,b)] for a,b in zip(nc,nk)])
L=np.array([LL[TRK[c]] for c in qc]);same=np.array([[TRK[c]==TRK[q] for c in a] for a,q in zip(nc,qc)])
raw=(nf-tru[:,None])*L[:,None];cor=raw+D
for K in (1,4,8):
    s=same[:,:K]
    r=np.where(s,raw[:,:K],np.nan);c=np.where(s,cor[:,:K],np.nan)
    rm=np.nanmedian(r,1);cm=np.nanmedian(c,1);ok=np.isfinite(rm)&(np.abs(rm)<50)
    print(K,'raw med abs',np.median(np.abs(rm[ok])).round(2),'mean',np.abs(rm[ok]).mean().round(2),' corrected med',np.median(np.abs(cm[ok])).round(2),'mean',np.abs(cm[ok]).mean().round(2))
# per-clip bias after correction
import pandas as pd
df=pd.DataFrame(dict(c=qc,r=np.nanmedian(np.where(same,raw,np.nan),1),k=np.nanmedian(np.where(same,cor,np.nan),1)))
df=df[np.abs(df.r)<50];g=df.groupby('c').agg(['mean','std']);print('clip bias abs mean raw',g['r']['mean'].abs().mean(),'cor',g['k']['mean'].abs().mean(),'within std',g['r']['std'].mean(),g['k']['std'].mean())
# per-clip robust estimates of start/end using pair-corrected neighbour fractions
est=np.where(same,nf+D/L[:,None]*0+(D/L[:,None]),np.nan)  # corrected neighbour frac -> estimate of query frac
estr=np.where(same,nf,np.nan)
tel=np.load('tel10.npy',allow_pickle=True).item()
out=[]
for c in np.unique(qc):
    m=np.where(qc==c)[0];Lc=L[m[0]];k=qk[m];o=np.argsort(k);m=m[o];k=k[o]
    tf=tru[m]
    for name,E in (('raw',estr),('cor',est)):
        e=np.nanmedian(E[m],1);ok=np.isfinite(e)&(np.abs(e-tf)*Lc<200)  # crude gate only to drop wrong-mode (uses truth: diagnostic only)
        if ok.sum()<10:continue
        # robust line fit e ~ a + b*k  (constant speed approx) on residual from truth not allowed; instead offset from true shape
        r=(e-tf)*Lc
        n=len(r);h=max(3,n//5)
        out.append((name,np.median(r[ok]),np.median(r[:h][ok[:h]]) if ok[:h].any() else np.nan,np.median(r[-h:][ok[-h:]]) if ok[-h:].any() else np.nan))
O=pd.DataFrame(out,columns=['n','all','st','en']);O['span']=O.en-O.st
print(O.groupby('n').agg(lambda x:np.nanmean(np.abs(x))).round(2))
