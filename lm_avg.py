"""Average log-prob curves of several learned map-matcher runs (renormalised). usage: lm_avg.py out.npy in1 in2 ..."""
import sys, numpy as np
from scipy.special import logsumexp
ds = [np.load(f, allow_pickle=True).item() for f in sys.argv[2:]]
out = {}
for c in ds[0]:
    n = min(len(d[c]) for d in ds); m = np.mean([d[c][:n] for d in ds], 0); out[c] = (m - logsumexp(m)).astype(np.float32)
np.save(sys.argv[1], out, allow_pickle=True); print('wrote', sys.argv[1], len(out))
