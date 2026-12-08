"""CHO upper bound: replace the VO yaw of the hybrid motion by the telemetry yaw (keeps audio distances), to see
how much unseen placement is limited by yaw quality. usage: oracle_yaw.py in.npy out.npy [noise_rad_per_step]"""
import sys, numpy as np
tel = np.load('tel10.npy', allow_pickle=True).item()
m = np.load(sys.argv[1], allow_pickle=True).item(); sd = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
rng = np.random.RandomState(0); out = {}
for c, v in m.items():
    T = tel[c]; n = min(len(v), len(T) - 1); y = np.deg2rad(np.diff(T[:n + 1, 2])); y = (y + np.pi) % (2 * np.pi) - np.pi
    mm = v.copy(); mm[:n, 2] = y + rng.normal(0, sd, n); out[c] = mm
np.save(sys.argv[2], out, allow_pickle=True); print('wrote', sys.argv[2])
