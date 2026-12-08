import json, numpy as np, pandas as pd
zv = np.load('knn_vv.npz'); vid = zv['vid']; lab = np.load('clusters.npy')
P = pd.read_pickle('val_bc1p.pkl').set_index('clip_id').loc[vid]
P['lab'] = lab
U = ['2025_dutch', '2025_miami', '2025_são_paulo']
g = []
sz = P.lab.value_counts()
for c in sz.index:
    m = P[P.lab == c]
    if sz[c] < 15 or not m.track.isin(U).mean() > 0.5: continue
    k = m.track.value_counts().index[0]
    g.append((f'{k} cl{c} n={sz[c]}', list(m.sample(min(5, len(m)), random_state=0).index)))
g = g[:14]
json.dump(g, open('peek_groups.json', 'w'), ensure_ascii=False); print([x[0] for x in g])
