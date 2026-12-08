"""Scale the step distances of a motion dict by a constant (sensitivity test for a distance bias).
usage: scale_motion.py in.npy out.npy factor"""
import sys, numpy as np
m = np.load(sys.argv[1], allow_pickle=True).item(); f = float(sys.argv[3])
out = {c: np.concatenate([v[:, :2] * f, v[:, 2:]], 1).astype(np.float32) for c, v in m.items()}
np.save(sys.argv[2], out, allow_pickle=True); print('wrote', sys.argv[2])
