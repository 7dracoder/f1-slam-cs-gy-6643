"""Where is the seen path score lost? Lap-honest sim clips. Map path from fractions built from:
 start (true | lfit), end (true | lfit), distance shape (telemetry speed | audio | hybrid VO/audio 0.85)."""
import numpy as np, pandas as pd, glob
from metric import TR, map_xy, s_path, umeyama
from fuse import vo_path
C = '/Volumes/T9/f1-work/cho/'
R = pd.read_pickle(C + 'lfit_sim2.pkl').set_index('clip_id')
tel = np.load('tel10.npy', allow_pickle=True).item()
au = np.load(C + 'aud_lap_ens.npy', allow_pickle=True).item(); hy = np.load(C + 'hyb_lap_0.85.npy', allow_pickle=True).item()
TS = np.array([.25, .35, .45, .55, .65, .75])
out = []
for c, r in R.iterrows():
    k = r.k; L = TR[k][2]; T10 = tel[c]; T = r['T']; n = len(T10)
    tk = np.arange(n) * 0.1
    Q = np.stack([np.interp(TS * T, tk, T10[:, j]) for j in (0, 1)], 1)
    shapes = {}
    v = T10[:, 3]; shapes['tel'] = np.concatenate([[0], np.cumsum(0.05 * (v[1:] + v[:-1]))])
    p = au[c][:n]; p = np.interp(np.arange(n), np.arange(len(p)), p); shapes['aud'] = np.concatenate([[0], np.cumsum(0.05 * (p[1:] + p[:-1]))])
    m = hy[c]; dd = np.concatenate([[0], np.cumsum(np.hypot(m[:, 0], m[:, 1]))]); shapes['hyb'] = np.interp(np.arange(n), np.arange(len(dd)), dd)
    row = {}
    for sn, d in shapes.items():
        u = np.interp(TS * T, tk, d) / max(np.interp(T, tk, d), 1e-6)
        for nm, fs, fe in (('true', r.tfs, r.tfe), ('pred', r.fs, r.fe), ('ts_pe', r.tfs, r.tfs + (r.fe - r.fs))):
            P = map_xy(k, np.clip(fs + u * (fe - fs), 0, 1)); row[f'{sn}_{nm}'] = s_path(P, Q)
    row['vo'] = s_path(vo_path(hy[c], T), Q)
    out.append(row)
O = pd.DataFrame(out); print(O.mean().round(4).to_string())
