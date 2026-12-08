import numpy as np,sys
K=int(sys.argv[1]) if len(sys.argv)>1 else 8
def mk(name,split,qclip,qk,nI,tid,tc):
    starts=np.concatenate([[0],np.cumsum(tc)]);cl=np.repeat(np.arange(len(tid)),tc)
    I=nI[:,:K];nclip=np.array(tid,dtype=object)[cl[I]];nk=(I-starts[cl[I]]).astype(np.int32)
    np.savez(name,qsplit=split,qclip=np.array(qclip,dtype=object),qk=np.array(qk,np.int32),nclip=nclip,nk=nk)
    print(name,nk.shape)
if __name__=='__main__':
    z=np.load('knn_sim2.npz',allow_pickle=True);tid,tc=z['tid'],z['tc']
    starts=np.concatenate([[0],np.cumsum(tc)]);cl=np.repeat(np.arange(len(tid)),tc);hq=z['hq']
    mk('job_sim.npz','train',np.array(tid,dtype=object)[cl[hq]],hq-starts[cl[hq]],z['hI'],tid,tc)
    v=np.load('knn_v1.npz',allow_pickle=True)
    vid,vc=v['vid'],v['vc'];qc=np.repeat(vid,vc);qk=np.concatenate([np.arange(n) for n in vc])
    mk('job_val.npz','validation',qc,qk,v['vI'],v['tid'],v['tc'])
