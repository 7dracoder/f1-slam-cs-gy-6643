"""Adaptive VO/map path blend on CHO: weight w = clip(a + b * agreement), agreement = normalised RMSE between the
map path and the Umeyama-aligned VO path. Leave-one-circuit-out grid search of (a, b); reports s_path."""
import numpy as np, pandas as pd, unicodedata
from metric import s_path, path_len
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); trk = dict(zip(t.clip_id, t.track))
P = np.load('/Volumes/T9/f1-work/cho/cho_paths.npy', allow_pickle=True).item()
cs = list(P); K = np.array([trk[c] for c in cs])
dis = np.array([np.sqrt(((P[c][0] - P[c][1]) ** 2).sum(1).mean()) / max(path_len(P[c][0]), 5) for c in cs])
W = np.linspace(0, 1, 11)
S = np.array([[s_path((1 - w) * P[c][0] + w * P[c][1], P[c][2]) for w in W] for c in cs])
print('fixed w:', {round(w, 1): round(S[:, i].mean(), 4) for i, w in enumerate(W)})
print('oracle per-clip best w: %.4f' % S.max(1).mean())
# bins of disagreement: best w per bin, leave-one-circuit-out
edges = np.quantile(dis, [0, .2, .4, .6, .8, 1]); b = np.clip(np.searchsorted(edges, dis, side='right') - 1, 0, 4)
tot = []
for k in np.unique(K):
    tr = K != k; te = ~tr
    best = {j: W[S[tr & (b == j)].mean(0).argmax()] for j in range(5)}
    tot += [S[i, list(W).index(best[b[i]])] for i in np.where(te)[0]]
    print(k, 'chosen w per disagreement bin', best)
print('LOCO adaptive s_path %.4f' % np.mean(tot), '| disagreement bin edges', np.round(edges, 3))
