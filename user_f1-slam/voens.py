"""make VO variants: ens = mean(a,b); smooth = 3-tap on ens dtheta/dx"""
import sys
import numpy as np
split = sys.argv[1]
a = np.load(f'vo_{split}_a.npy', allow_pickle=True).item(); b = np.load(f'vo_{split}_b.npy', allow_pickle=True).item()
ens = {k: (a[k] + b[k]) / 2 for k in b}
np.save(f'vo_{split}_ens.npy', ens, allow_pickle=True)
ker = np.array([0.25, 0.5, 0.25])
sm = {}
for k, m in ens.items():
    m = m.copy()
    if len(m) > 3:
        for j in (0, 2):
            m[:, j] = np.convolve(np.pad(m[:, j], 1, mode='edge'), ker, 'valid')
    sm[k] = m
np.save(f'vo_{split}_sm.npy', sm, allow_pickle=True)
print(len(ens))
