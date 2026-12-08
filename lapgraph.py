"""Same-lap graph over all train clips from telemetry: clips on one circuit whose fraction ranges overlap and whose
speed traces agree on the overlap belong to one lap stream. Edge (a, b, dt): clip b time = clip a time + dt.
Connected components = laps. -> /Volumes/T9/f1-work/ls/lapgraph.npy {clip: (lap_id, t_offset_in_lap)}"""
import numpy as np, pandas as pd, unicodedata
from collections import deque
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s))
tel = np.load('tel10.npy', allow_pickle=True).item()
import os
if os.environ.get('EXCL_HO'): t = t[~t.clip_id.isin(set(pd.read_csv('train.csv').clip_id.sample(1500, random_state=1)))]
adj = {}
for k, g in t.groupby('track'):
    g = g.sort_values('fraction_start').values  # clip_id, track, fs, fe, ...
    ids = g[:, 0]; fs = g[:, 2].astype(float); fe = g[:, 3].astype(float)
    for i in range(len(ids)):
        a = ids[i]; Ta = tel[a]; ta = np.arange(len(Ta)) * 0.1
        j = i + 1
        while j < len(ids) and fs[j] < fe[i]:
            b = ids[j]; lo, hi = fs[j], min(fe[i], fe[j])
            if hi - lo > 0.002:
                Tb = tel[b]; f = np.linspace(lo, hi, 15)
                if np.abs(np.interp(f, Ta[:, 4], Ta[:, 3]) - np.interp(f, Tb[:, 4], Tb[:, 3])).mean() < float(__import__("os").environ.get("SDV", 0.1)):
                    dt = np.interp(lo, Tb[:, 4], np.arange(len(Tb)) * 0.1) - np.interp(lo, Ta[:, 4], ta)
                    adj.setdefault(a, []).append((b, dt)); adj.setdefault(b, []).append((a, -dt))
            j += 1
lap = {}; lid = 0
for c in t.clip_id:
    if c in lap: continue
    lap[c] = (lid, 0.0); dq = deque([c])
    while dq:
        x = dq.popleft(); _, tx = lap[x]
        for y, dt in adj.get(x, []):
            if y not in lap: lap[y] = (lid, tx - dt); dq.append(y)   # y time = x time + dt  -> lap time of y's t=0 is tx - dt
    lid += 1
sizes = pd.Series([v[0] for v in lap.values()]).value_counts()
print('laps', lid, 'clips in laps of size>=2: %d' % sizes[sizes >= 2].sum(), 'max lap size', sizes.max())
np.save(os.environ.get('OUT', '/Volumes/T9/f1-work/ls/lapgraph.npy'), lap, allow_pickle=True)
