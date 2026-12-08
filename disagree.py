"""Calibration of the seen sim to validation: start positions from three retrieval systems (knn_v1 DINOv2,
knn2 DINOv2 cropped above the car, knn3 fine-tuned place model), each fitted with lfit. Pairwise disagreement
on sim holdout vs val seen clips, and a three-way variance split (assumes independent errors)."""
import json, numpy as np, pandas as pd, unicodedata
from metric import TR
from lfit import fit, vo_dist, F, TRK
from fuse import UNSEEN
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
dur = json.load(open('durations.json'))
NAMES = ['v1', 'emb2', 'knn3']
A = [np.load(f + '.npz', mmap_mode='r') for f in ('knn_v1', 'knn2_v1', '/Volumes/T9/f1-work/knn3_v1')]
tid, tc = A[0]['tid'], A[0]['tc']
cl = np.repeat(np.arange(len(tid)), tc)
Fg = np.concatenate([F[c][:n] for c, n in zip(tid, tc)]); Tg = np.array([TRK[c] for c in tid])[cl]
ARR = {key: [(np.asarray(z[key + 'I'][:, :8]), np.asarray(z[key + 'S'][:, :8]).astype(np.float32)) for z in A] for key in ('h', 'v')}


def one(I, S, k, d, T):
    L = TR[k][2]; ok = Tg[I] == k
    X = np.where(ok, Fg[I] * L, 0); W = np.exp((S - 1) * 20) * ok
    r = fit(X, W, d, k, T)
    return None if r is None else r['fs'] * L


def run(split, clips, rows_of, trk, vo, Tof, key):
    out = []
    for c in clips:
        k = trk[c]; rr = rows_of[c]; d = vo_dist(vo[c], len(rr))
        e = [one(I[rr], S[rr], k, d, Tof(c)) for I, S in ARR[key]]
        if None not in e: out.append(e)
    E = np.array(out)
    pairs = [(0, 1), (0, 2), (1, 2)]
    v = {}
    for a, b in pairs:
        x = np.clip(np.abs(E[:, a] - E[:, b]), 0, 30); v[(a, b)] = (x ** 2).mean()
        print(split, NAMES[a], 'vs', NAMES[b], 'median %.2f rms(cap30) %.2f' % (np.median(np.abs(E[:, a] - E[:, b])), np.sqrt(v[(a, b)])))
    s0 = (v[(0, 1)] + v[(0, 2)] - v[(1, 2)]) / 2; s1 = (v[(0, 1)] + v[(1, 2)] - v[(0, 2)]) / 2; s2 = (v[(0, 2)] + v[(1, 2)] - v[(0, 1)]) / 2
    print(split, 'independent error rms: v1 %.2f emb2 %.2f knn3 %.2f' % tuple(np.sqrt(np.maximum([s0, s1, s2], 0))))


hq = np.asarray(A[0]['hq']); qcl = cl[hq]
rows = {}
for r, ci in enumerate(qcl): rows.setdefault(tid[ci], []).append(r)
rows = {c: np.array(v) for c, v in rows.items()}
vot = np.load('vo_train.npy', allow_pickle=True).item()
HID = {'2025_british', '2025_hungarian', '2025_spanish'}
cs = [c for c in rows if t.track[c] not in HID]
run('sim', cs, rows, t.track.to_dict(), vot, lambda c: t.duration_s[c], 'h')
vid, vc = A[0]['vid'], A[0]['vc']; st = np.concatenate([[0], np.cumsum(vc)])
sub = pd.read_csv('sub_A1.csv').set_index('clip_id')
vrows = {c: np.arange(st[i], st[i + 1]) for i, c in enumerate(vid)}
vov = np.load('vo_validation.npy', allow_pickle=True).item()
seen = [c for c in vid if sub.track[c] not in UNSEEN]
rng = np.random.RandomState(0); seen = list(rng.choice(seen, 1500, replace=False))
run('val', seen, vrows, sub.track.to_dict(), vov, lambda c: dur[c] - 0.02, 'v')
