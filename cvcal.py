import numpy as np
tel = np.load('tel10.npy', allow_pickle=True).item()
cv = np.load('cvrot_train.npy', allow_pickle=True).item()
vo = np.load('vo_train_b.npy', allow_pickle=True).item()
Y, C, V = [], [], []
for c, r in cv.items():
    d = tel[c]; n = min(len(r), len(d) - 1, len(vo[c]))
    dth = np.deg2rad(np.diff(d[:n + 1, 2])); dth = (dth + np.pi) % (2 * np.pi) - np.pi
    Y.append(dth); C.append(r[:n, 3]); V.append(vo[c][:n, 2])
Y, C, V = map(np.concatenate, (Y, C, V))
ok = ~np.isnan(C)
print('nan frac', 1 - ok.mean())
for s in (1, -1):
    e = s * C[ok] - Y[ok]
    print('sign', s, 'cv mae', np.abs(e).mean(), 'median', np.median(np.abs(e)))
print('net mae', np.abs(V - Y).mean(), 'median', np.median(np.abs(V - Y)))
b = np.polyfit(C[ok], Y[ok], 1); print('fit', b)
