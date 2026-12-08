"""Seen circuits: VO/map path blend weight, global vs per circuit (chosen on one half of the clips, scored on the
other), on the lap-honest sim paths (lap_paths.npy)."""
import numpy as np, pandas as pd
from metric import s_path
P = np.load('/Volumes/T9/f1-work/cho/lap_paths.npy', allow_pickle=True).item()
W = np.round(np.arange(0, 1.01, 0.1), 1)
rows = []
for c, (Pm, Pv, Q, k) in P.items():
    rows.append([c, k, int(c[:6], 16) % 2] + [s_path((1 - w) * Pm + w * Pv, Q) for w in W])
R = pd.DataFrame(rows, columns=['c', 'k', 'h'] + list(W))
print('global:', R[list(W)].mean().round(4).to_dict())
tot = []
for h in (0, 1):
    A, B = R[R.h == h], R[R.h != h]
    best = {k: W[np.argmax(g[list(W)].mean().values)] for k, g in A.groupby('k')}
    tot += [r[best.get(r.k, 0.5)] for _, r in B.iterrows()]
print('per-circuit (cross-half) s_path %.4f' % np.mean(tot))
print({k: W[np.argmax(g[list(W)].mean().values)] for k, g in R.groupby('k')})
