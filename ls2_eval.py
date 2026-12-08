"""Seen sequence model v2: per-frame position error, and clip start = weighted median of (pos_i - d_i)."""
import json, sys, numpy as np, pandas as pd, unicodedata
from metric import TR
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
tel = np.load('tel10.npy', allow_pickle=True).item(); P = np.load(sys.argv[1], allow_pickle=True).item()
car = set(json.load(open('modal/car_clips.json')))
for nm, sel in (('lap-honest ho1', lambda c: c not in car), ('car-held-out', lambda c: c in car)):
    fe, se = [], []
    for c, (pos, conf) in P.items():
        if not sel(c): continue
        k = t.track[c]; L = TR[k][2]; T = tel[c]; n = min(len(pos), len(T))
        true = T[:n, 4] * L; fe.append(np.median(np.abs(pos[:n] - true)))
        d = np.concatenate([[0], np.cumsum(0.05 * (T[1:n, 3] + T[:n - 1, 3]))])
        s = pos[:n] - d; w = conf[:n]; o = np.argsort(s); cw = np.cumsum(w[o]); s0 = s[o][np.searchsorted(cw, cw[-1] / 2)]
        se.append(abs(s0 - true[0]))
    se = np.array(se)
    print(nm, 'n', len(se), 'per-frame median err %.1f m | clip start es med %.2f ss %.4f' % (np.median(fe), np.median(se), np.maximum(0, 1 - se / 100).mean()))
