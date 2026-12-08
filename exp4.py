import numpy as np,pandas as pd
meta=np.load('pairmeta.npy',allow_pickle=True).item();F,TRK,LL=meta['F'],meta['trk'],meta['L']
z=np.load('knn_sim2.npz',allow_pickle=True);tid,tc=z['tid'],z['tc'];hq,hI,hS=z['hq'],z['hI'],z['hS']
st=np.concatenate([[0],np.cumsum(tc)]);cl=np.repeat(np.arange(len(tid)),tc)
Fg=np.concatenate([F[c][:n] for c,n in zip(tid,tc)]);Tg=np.array([TRK[tid[i]] for i in cl])
qc=cl[hq];qk=hq-st[qc]
out=[]
for c in np.unique(qc)[:400]:
    m=qc==c;idx=np.where(m)[0];tr=TRK[tid[c]];L=LL[tr]
    tru=F[tid[c]][qk[idx]]
    est=[]
    for r in idx:
        I=hI[r,:8];S=hS[r,:8].astype(float);ok=Tg[I]==tr
        if ok.sum()==0:est.append(np.nan);continue
        w=np.exp((S[ok]-1)*20);est.append(np.average(Fg[I[ok]],weights=w))
    est=np.array(est);e=(est-tru)*L;e=e[np.isfinite(e)&(np.abs(e)<100)]
    if len(e)>10:out.append((e.mean(),e.std(),np.median(np.abs(e-np.median(e)))))
o=np.array(out);print('clip bias std',o[:,0].std(),'mean abs bias',np.abs(o[:,0]).mean(),'within-clip std mean',o[:,1].mean())
