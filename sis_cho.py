"""Same-lap sister pairs among CHO clips (telemetry: overlapping fractions + identical speed trace) with the exact
time offset dt (clip b time = clip a time + dt). Indices are knn_cho clip indices. -> sis_cho.npy"""
import numpy as np, pandas as pd, unicodedata
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
tel = np.load('tel10.npy', allow_pickle=True).item()
z = np.load('/Volumes/T9/f1-work/cho/knn_cho.npz'); tid, tc, hq = z['tid'], z['tc'], z['hq']
cl = np.repeat(np.arange(len(tid)), tc); clips = sorted(set(cl[hq]))
df = pd.DataFrame(dict(ci=clips, k=[t.track[tid[c]] for c in clips], fs=[t.fraction_start[tid[c]] for c in clips], fe=[t.fraction_end[tid[c]] for c in clips]))
out = {}
for k, g in df.groupby('k'):
    g = g.values
    for x in range(len(g)):
        a, _, fa, ea = g[x]; Ta = tel[tid[a]]
        for y in range(len(g)):
            b, _, fb, eb = g[y]
            if b <= a or fb >= ea or eb <= fa or min(ea, eb) - max(fa, fb) < 0.002: continue
            Tb = tel[tid[b]]; f = np.linspace(max(fa, fb), min(ea, eb), 15)
            if np.abs(np.interp(f, Ta[:, 4], Ta[:, 3]) - np.interp(f, Tb[:, 4], Tb[:, 3])).mean() >= 0.5: continue
            f0 = max(fa, fb)
            dt = np.interp(f0, Tb[:, 4], np.arange(len(Tb)) * 0.1) - np.interp(f0, Ta[:, 4], np.arange(len(Ta)) * 0.1)
            out[(a, b)] = float(dt)
np.save('/Volumes/T9/f1-work/cho/sis_cho.npy', out, allow_pickle=True); print('pairs', len(out))
