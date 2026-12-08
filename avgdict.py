"""Average several speed dicts (clip -> array). usage: avgdict.py out.npy in1.npy in2.npy ..."""
import sys, numpy as np
ds = [np.load(f, allow_pickle=True).item() for f in sys.argv[2:]]
out = {c: np.mean([d[c][:min(len(x[c]) for x in ds)] for d in ds], 0).astype(np.float32) for c in ds[0]}
np.save(sys.argv[1], out, allow_pickle=True); print('wrote', sys.argv[1], len(out))
