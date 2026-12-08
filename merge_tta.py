"""Per-clip choice between normal and camera-shifted retrieval: take the shifted neighbours when the clip's mean
top-1 similarity is higher by more than MARGIN. usage: merge_tta.py base.npz shifted.npz out.npz [margin]"""
import sys, numpy as np, pandas as pd
a = np.load(sys.argv[1]); b = np.load(sys.argv[2]); out = sys.argv[3]; mg = float(sys.argv[4]) if len(sys.argv) > 4 else 0.002
vid, vc = a['vid'], a['vc']; cl = np.repeat(np.arange(len(vid)), vc)
sa = pd.Series(a['vS'][:, 0].astype(float)).groupby(cl).mean().values; sb = pd.Series(b['vS'][:, 0].astype(float)).groupby(cl).mean().values
use = (sb > sa + mg)[cl]
vI = np.where(use[:, None], b['vI'], a['vI']); vS = np.where(use[:, None], b['vS'], a['vS'])
np.savez(out, tid=a['tid'], tc=a['tc'], vid=vid, vc=vc, vI=vI, vS=vS, **{k: a[k] for k in ('hq', 'hI', 'hS') if k in a.files})
print('clips switched %.3f' % (sb > sa + mg).mean())
