"""Is speed observable from road flow at 50 fps vs 10 fps? Farneback flow on local mp4s, road band,
per-row mean |flow| summed over a 0.1 s step, correlated with the speed channel."""
import glob, subprocess, numpy as np, os
import cv2
tel = np.load('tel10.npy', allow_pickle=True).item()
W, H = 384, 216
rows = {1: [], 5: []}; spd = {1: [], 5: []}
for p in sorted(glob.glob('/Volumes/T9/f1-work/mp4/[0-9a-f]*.mp4')):
    c = os.path.basename(p)[:-4]
    if c not in tel: continue
    raw = subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', p, '-vf', f'scale={W}:{H},format=gray', '-f', 'rawvideo', '-'], capture_output=True).stdout
    V = np.frombuffer(raw, np.uint8).reshape(-1, H, W)
    T = tel[c]; nst = min((len(V) - 1) // 5, len(T) - 1)
    for gap in (1, 5):
        for i in range(nst):
            acc = np.zeros(27)
            pairs = [(5 * i + j, 5 * i + j + 1) for j in range(5)] if gap == 1 else [(5 * i, 5 * i + 5)]
            for a, b in pairs:
                f = cv2.calcOpticalFlowFarneback(V[a], V[b], None, 0.5, 4, 21, 3, 5, 1.1, 0)
                acc += np.abs(f[..., 1]).reshape(27, 8, W).mean((1, 2))  # vertical flow per pooled row
            rows[gap].append(acc); spd[gap].append(0.5 * (T[i, 3] + T[i + 1, 3]))
    del V, raw
for gap in (1, 5):
    R = np.array(rows[gap]); S = np.array(spd[gap])
    print('gap', gap, 'n', len(S), 'row corr with speed:', ' '.join('%d:%.2f' % (r, np.corrcoef(R[:, r], S)[0, 1]) for r in range(0, 27, 2)))
