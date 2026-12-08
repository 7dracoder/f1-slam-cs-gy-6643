"""Inputs for the learned map matcher: per-circuit map heading on a 1 m arc grid (MAPS), train clip ids per
circuit, and the CHO / validation hybrid motions (VO yaw + audio distance). Writes /Volumes/T9/f1-work/lm/*.npy"""
import os, numpy as np, pandas as pd, unicodedata
from mapmatch import MAPS
from fuse import UNSEEN
O = '/Volumes/T9/f1-work/lm/'; os.makedirs(O, exist_ok=True)
np.save(O + 'maps.npy', {k: dict(sg=v[0].astype(np.float32), th=v[1].astype(np.float32), fr=v[3].astype(np.float32)) for k, v in MAPS.items()}, allow_pickle=True)
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s))
np.save(O + 'train_meta.npy', dict(clip=np.array(list(t.clip_id), dtype=object), track=np.array(list(t.track), dtype=object), T=t.duration_s.to_numpy(np.float32)), allow_pickle=True)
C = '/Volumes/T9/f1-work/cho/'
np.save(O + 'cho_motion.npy', np.load(C + 'hyb2_cho_1.0.npy', allow_pickle=True).item(), allow_pickle=True)
sub = pd.read_csv('sub_A11.csv')
mo = np.load(C + 'hyb9_val_u.npy', allow_pickle=True).item()
u = sub[sub.track.isin(UNSEEN)]
np.save(O + 'val_unseen_motion.npy', {c: mo[c] for c in u.clip_id}, allow_pickle=True)
np.save(O + 'val_unseen_meta.npy', dict(clip=np.array(list(u.clip_id), dtype=object), track=np.array(list(u.track), dtype=object)), allow_pickle=True)
print('ok', len(u))
