"""How good is the geometric (OpenCV essential-matrix) yaw in cvrot_train.npy vs telemetry, compared with VO yaw?"""
import numpy as np
d = np.load('cvrot_train.npy', allow_pickle=True).item(); k = list(d)[0]
print(len(d), np.asarray(d[k]).shape, np.asarray(d[k])[:3])
tel = np.load('tel10.npy', allow_pickle=True).item()
vo = np.load('vo_train.npy', allow_pickle=True).item()
E, V, M = [], [], []
for c, r in d.items():
    r = np.asarray(r, float); T = tel[c]; n = min(len(r), len(T) - 1)
    yt = np.deg2rad(np.diff(T[:n + 1, 2])); yt = (yt + np.pi) % (2 * np.pi) - np.pi
    y = r[:n, 0]; ok = np.isfinite(y)
    if ok.sum() < 10: continue
    E.append(np.corrcoef(y[ok], yt[ok])[0, 1]); M.append(np.abs(y[ok] - yt[ok]).mean())
    if c in vo: V.append(np.corrcoef(vo[c][:n, 2], yt)[0, 1])
print('cvrot yaw corr %.3f mae %.4f | vo yaw corr %.3f' % (np.nanmedian(E), np.nanmedian(M), np.nanmedian(V)))
