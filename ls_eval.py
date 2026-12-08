"""Score the seen sequence model on the held-out sets: car-held-out clips (car_clips.json) and lap-honest ho1 clips;
compare with lfit (lfit_sim2.pkl / lfit_carout.pkl / carsim positions) and test blends."""
import json, sys, numpy as np, pandas as pd, unicodedata
from metric import TR
from mapmatch import MAPS
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
P = np.load(sys.argv[1], allow_pickle=True).item()
car = set(json.load(open('modal/car_clips.json')))
LAP = pd.read_pickle('/Volumes/T9/f1-work/cho/lfit_sim2.pkl').set_index('clip_id')
for nm, cs in (('lap-honest ho1', [c for c in LAP.index if c in P and c not in car]), ('car-held-out', [c for c in P if c in car])):
    rows = []
    for c in cs:
        k = t.track[c]; L = TR[k][2]; s_true = t.fraction_start[c] * L; span_t = (t.fraction_end[c] - t.fraction_start[c]) * L
        s, sp, conf = P[c]
        r = dict(es=abs(s - s_true), ep=abs(sp - span_t), conf=conf)
        if c in LAP.index: r['es_l'] = abs(LAP.fs[c] * L - s_true); r['s_l'] = LAP.fs[c] * L; r['s'] = s; r['st'] = s_true
        rows.append(r)
    R = pd.DataFrame(rows)
    print(nm, 'n', len(R), 'model ss %.4f (es med %.2f) span sn %.4f (ep med %.2f)' % (np.maximum(0, 1 - R.es / 100).mean(), R.es.median(), np.maximum(0, 1 - R.ep / 60).mean(), R.ep.median()))
    if 'es_l' in R:
        Rl = R.dropna(subset=['es_l'])
        for w in (0, 0.2, 0.3, 0.5):
            e = np.abs((1 - w) * Rl.s_l + w * Rl.s - Rl.st)
            print('   blend w %.1f with lfit: ss %.4f' % (w, np.maximum(0, 1 - e / 100).mean()))
