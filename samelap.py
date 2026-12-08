"""Find train clips cut from the same lap as each sim-holdout clip (overlapping fraction range and identical
speed trace on the overlap). Writes /Volumes/T9/f1-work/cho/samelap.npy: holdout clip -> set of same-lap clips.
Also reports how often kNN neighbours of holdout frames come from the same lap."""
import numpy as np, pandas as pd, unicodedata
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s))
tel = np.load('tel10.npy', allow_pickle=True).item()
ho = set(t.clip_id.sample(1500, random_state=1))
out = {}
for k, g in t.groupby('track'):
    g = g.reset_index(drop=True)
    fs, fe = g.fraction_start.values, g.fraction_end.values
    for i in np.where(g.clip_id.isin(ho))[0]:
        a = g.clip_id[i]; Ta = tel[a]; same = set()
        cand = np.where((fs < fe[i]) & (fe > fs[i]))[0]
        for j in cand:
            b = g.clip_id[j]
            if b == a: continue
            Tb = tel[b]; lo, hi = max(fs[i], fs[j]), min(fe[i], fe[j])
            if hi - lo < 0.002: continue
            f = np.linspace(lo, hi, 20)
            va = np.interp(f, Ta[:, 4], Ta[:, 3]); vb = np.interp(f, Tb[:, 4], Tb[:, 3])
            if np.abs(va - vb).mean() < 0.5: same.add(b)
        out[a] = same
np.save('/Volumes/T9/f1-work/cho/samelap.npy', out, allow_pickle=True)
n = np.array([len(v) for v in out.values()])
print('holdout clips', len(out), 'with >=1 same-lap clip in train: %.3f, mean count %.2f' % ((n > 0).mean(), n.mean()))
