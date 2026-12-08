"""Geometric speed test on a few raw mp4s: LK flow on the road band, ground-plane model dy = s*y^2 (s = v*dt/h),
at frame gap 1 (0.02 s) and 5 (0.1 s). Compares the per-0.1 s estimate with the true step distance.
usage: flowtest.py n_clips track"""
import sys, json, subprocess, numpy as np, pandas as pd, cv2, requests, unicodedata, os
URL = "https://huggingface.co/datasets/pxndey/csgy6643-p5/resolve/main/train.tar"
idx = {c: (o, s) for c, o, s in json.load(open('train_index.json'))}
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s))
tel = np.load('tel10.npy', allow_pickle=True).item()
n, k = int(sys.argv[1]), sys.argv[2]
W, H = 640, 360; F = 980 * W / 1920
out_dir = '/Volumes/T9/f1-work/mp4'
res = []
for c in t[t.track == k].clip_id.sample(n, random_state=0):
    p = f'{out_dir}/{c}.mp4'
    if not os.path.exists(p):
        o, s = idx[c]; r = requests.get(URL, headers={"Range": f"bytes={o}-{o + s - 1}"}, timeout=120); open(p, 'wb').write(r.content)
    raw = subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', p, '-vf', f'scale={W}:{H},format=gray', '-f', 'rawvideo', '-'], capture_output=True).stdout
    V = np.frombuffer(raw, np.uint8).reshape(-1, H, W)
    # road band rows (from frame layout): 18%..52% of height; horizon guess ~ 14%
    r0, r1, hz = int(.20 * H), int(.50 * H), .13 * H
    mask = np.zeros((H, W), np.uint8); mask[r0:r1, int(.1 * W):int(.9 * W)] = 255

    def step_scale(a, b):
        pts = cv2.goodFeaturesToTrack(a, 300, 0.01, 6, mask=mask)
        if pts is None or len(pts) < 10: return np.nan
        q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None, winSize=(21, 21), maxLevel=4)
        ok = ok.ravel() == 1; p0 = pts[ok, 0]; p1 = q[ok, 0]
        y0 = (p0[:, 1] - hz) / F; y1 = (p1[:, 1] - hz) / F
        good = (y0 > 0.02) & (y1 > y0)
        if good.sum() < 8: return np.nan
        # ground plane forward motion: 1/y1 = 1/y0 - dz/h  ->  dz/h = 1/y0 - 1/y1
        return np.median(1 / y0[good] - 1 / y1[good])
    T = tel[c]; nst = min((len(V) - 1) // 5, len(T) - 1)
    g1 = np.array([np.nansum([step_scale(V[5 * i + j], V[5 * i + j + 1]) for j in range(5)]) for i in range(nst)])
    g5 = np.array([step_scale(V[5 * i], V[5 * i + 5]) for i in range(nst)])
    tr = np.hypot(np.diff(T[:nst + 1, 0]), np.diff(T[:nst + 1, 1]))
    for a, b, d in zip(g1, g5, tr): res.append(dict(c=c, g1=a, g5=b, tr=d))
    del V, raw
R = pd.DataFrame(res).dropna()
for col in ('g1', 'g5'):
    h = np.median(R.tr / R[col])
    e = R[col] * h
    print(col, 'implied h %.3f' % h, 'corr %.3f' % np.corrcoef(R[col], R.tr)[0, 1], 'rel err %.3f' % np.median(np.abs(e - R.tr) / R.tr))
    for lo, hi in ((0, 4), (4, 6), (6, 8), (8, 12)):
        m = (R.tr >= lo) & (R.tr < hi)
        if m.sum(): print('   step %d-%d m: est/true %.3f (n=%d)' % (lo, hi, (e[m].sum() / R.tr[m].sum()), m.sum()))
    print('   per-clip ratio std %.3f' % (R.assign(e=e).groupby('c').apply(lambda x: x.e.sum() / x.tr.sum()).std()))
