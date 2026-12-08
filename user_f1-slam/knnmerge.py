"""merge neighbour lists of two kNN files (same queries): concat, dedupe, sort by sim.
usage: knnmerge.py a.npz b.npz out.npz key1,key2 ..."""
import sys
import numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2]); out = dict(a)
for pair in sys.argv[4:]:
    ki, ks = pair.split(',')
    I = np.concatenate([a[ki], b[ki]], 1); S = np.concatenate([a[ks], b[ks]], 1).astype(np.float32)
    o = np.argsort(-S, 1, kind='stable'); I = np.take_along_axis(I, o, 1); S = np.take_along_axis(S, o, 1)
    dup = np.zeros_like(I, bool); dup[:, 1:] = I[:, 1:] == I[:, :-1]
    # duplicates (same frame from both) sink to the end
    S2 = np.where(dup, -2, S); o = np.argsort(-S2, 1, kind='stable')
    out[ki] = np.take_along_axis(I, o, 1)[:, :32]; out[ks] = np.take_along_axis(S2, o, 1)[:, :32].astype(np.float16)
np.savez(sys.argv[3], **out); print('ok')
