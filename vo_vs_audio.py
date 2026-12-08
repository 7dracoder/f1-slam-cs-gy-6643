"""Domain-shift check: per-clip VO distance / audio distance, sim (lap-honest models) vs validation (seen and unseen)."""
import glob, numpy as np, pandas as pd, unicodedata
from fuse import UNSEEN
C = '/Volumes/T9/f1-work/cho/'


def ratios(vo, au, clips):
    r = []
    for c in clips:
        m = vo[c]; p = au[c]; n = min(len(m), len(p) - 1)
        r.append(np.hypot(m[:n, 0], m[:n, 1]).sum() / (0.05 * (p[:n] + p[1:n + 1])).sum())
    return np.array(r)


def show(nm, r):
    print('%-22s n %5d  median %.3f  std %.3f  IQR %.3f  frac |r-1|>0.1: %.3f' % (nm, len(r), np.median(r), r.std(), np.subtract(*np.quantile(r, [.75, .25])), (np.abs(r - 1) > 0.1).mean()))


vl = {}
for f in glob.glob(C + 'vo_train_lap*.npy'): vl.update(np.load(f, allow_pickle=True).item())
al = np.load(C + 'aud_lap_ens.npy', allow_pickle=True).item()
show('sim lap-honest', ratios(vl, al, list(al)))
vt = np.load('vo_train.npy', allow_pickle=True).item(); af = np.load(C + 'aud_full_ens.npy', allow_pickle=True).item()
show('sim (sisters in train)', ratios(vt, af, list(af)))
vv = np.load('vo_validation.npy', allow_pickle=True).item(); av = np.load(C + 'aud_full_ens_val.npy', allow_pickle=True).item()
sub = pd.read_csv('sub_A1.csv').set_index('clip_id')
seen = [c for c in vv if sub.track[c] not in UNSEEN]; uns = [c for c in vv if sub.track[c] in UNSEEN]
show('val seen', ratios(vv, av, seen)); show('val unseen', ratios(vv, av, uns))
vc = {}
for f in glob.glob(C + 'vo_train_cho*.npy'): vc.update(np.load(f, allow_pickle=True).item())
ac = np.load(C + 'aud_cho_ens.npy', allow_pickle=True).item()
show('CHO held-out circuits', ratios(vc, ac, list(vc)))
