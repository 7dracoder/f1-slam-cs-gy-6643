"""Montage of first frames: train vs val clips of one circuit, to see whether val drivers/cars differ."""
import sys, pickle, io, glob, numpy as np, pandas as pd, unicodedata
from PIL import Image
k = sys.argv[1]; out = sys.argv[2]
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s))
sub = pd.read_csv('sub_A3.csv')
tr_ids = set(t[t.track == k].clip_id); va_ids = set(sub[sub.track == k].clip_id)
def grab(files, ids, n):
    ims = []
    for f in files:
        d = pickle.load(open(f, 'rb'))
        for c, fs in d.items():
            if c in ids:
                ims.append(Image.open(io.BytesIO(fs[len(fs) // 2])).convert('RGB').resize((192, 108)))
                if len(ims) >= n: return ims
    return ims
A = grab(sorted(glob.glob('/Volumes/T9/f1-work/framespk/train/*.pkl')), tr_ids, 24)
B = grab(sorted(glob.glob('/Volumes/T9/f1-work/framespk/validation/*.pkl')), va_ids, 24)
W = Image.new('RGB', (192 * 6, 108 * 8), 'white')
for i, im in enumerate(A[:24]): W.paste(im, ((i % 6) * 192, (i // 6) * 108))
for i, im in enumerate(B[:24]): W.paste(im, ((i % 6) * 192, 432 + (i // 6) * 108))
W.save(out); print('train', len(A), 'val', len(B))
