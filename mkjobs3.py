import numpy as np
from mkjobs import mk
z = np.load('knn3_sim.npz', allow_pickle=True); tid, tc = z['tid'], z['tc']
starts = np.concatenate([[0], np.cumsum(tc)]); cl = np.repeat(np.arange(len(tid)), tc); hq = z['hq']
mk('job3_sim.npz', 'train', np.array(tid, dtype=object)[cl[hq]], hq - starts[cl[hq]], z['hI'], tid, tc)
v = np.load('/Volumes/T9/f1-work/knn3_v1.npz', allow_pickle=True)
vid, vc = v['vid'], v['vc']; qc = np.repeat(vid, vc); qk = np.concatenate([np.arange(n) for n in vc])
mk('job3_val.npz', 'validation', qc, qk, v['vI'], v['tid'], v['tc'])
