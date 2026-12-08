"""Cluster clips by car: per-clip mean DINOv2 embedding minus its circuit mean, KMeans.
Reports train/val share per cluster, and per-cluster bias of audio and VO distance against truth (train)."""
import numpy as np, pandas as pd, unicodedata, glob
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
C = '/Volumes/T9/f1-work/cho/'
z = np.load('/Volumes/T9/f1-work/clipemb.npz'); ids, sp, E = z['ids'], z['split'], z['emb'].astype(np.float32)
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s))
sub = pd.read_csv('sub_A3.csv')
trk = {**dict(zip(t.clip_id, t.track)), **dict(zip(sub.clip_id, sub.track))}
k = np.array([trk[c] for c in ids])
R = E.copy()
for kk in np.unique(k):
    m = k == kk; R[m] -= R[m].mean(0)
R /= np.linalg.norm(R, axis=1, keepdims=True) + 1e-9
P = PCA(64, random_state=0).fit_transform(R)
lab = KMeans(int(__import__('os').environ.get('K', 24)), n_init=4, random_state=0).fit_predict(P)
np.save('/Volumes/T9/f1-work/carclust.npy', dict(ids=ids, lab=lab), allow_pickle=True)
df = pd.DataFrame(dict(c=ids, sp=sp, lab=lab))
ct = pd.crosstab(df.lab, df.sp); ct['val_share'] = (ct.validation / ct.sum(1)).round(2)
print(ct.sort_values('val_share').to_string())
tel = np.load('tel10.npy', allow_pickle=True).item()
def bias(dct, name):
    rows = []
    for c, p in dct.items():
        T = tel[c]; n = min(len(T) - 1, len(p) - 1)
        if n < 5: continue
        true = np.hypot(np.diff(T[:n + 1, 0]), np.diff(T[:n + 1, 1])).sum()
        if p.ndim == 2: est = np.hypot(p[:n, 0], p[:n, 1]).sum()
        else: est = (0.05 * (p[:n] + p[1:n + 1])).sum()
        rows.append((c, est / true))
    B = pd.DataFrame(rows, columns=['c', 'r']).merge(df, on='c')
    g = B.groupby('lab').r.agg(['median', 'size'])
    print(name, 'per-cluster median ratio spread (std over clusters with n>=15): %.4f ; within-cluster std %.4f' % (
        g[g['size'] >= 15]['median'].std(), B.groupby('lab').r.std().median()))
    return g
ga = bias(np.load(C + 'aud_lap_ens.npy', allow_pickle=True).item(), 'audio lap-honest')
vl = {}
for f in glob.glob(C + 'vo_train_lap*.npy'): vl.update(np.load(f, allow_pickle=True).item())
gv = bias(vl, 'VO lap-honest')
gc = bias(np.load(C + 'aud_cho_ens.npy', allow_pickle=True).item(), 'audio CHO')
print(pd.concat([ga.add_prefix('aud_'), gv.add_prefix('vo_'), gc.add_prefix('cho_')], axis=1).round(3).to_string())
