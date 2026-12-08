"""Engine-audio check: does the dominant engine frequency track the car speed (per gear)?
Extract mono 16 kHz audio, STFT, harmonic-sum pitch in 150-1100 Hz per 0.1 s, compare with speed_mps."""
import glob, os, subprocess, numpy as np
tel = np.load('tel10.npy', allow_pickle=True).item()
SR = 16000
for p in sorted(glob.glob('/Volumes/T9/f1-work/mp4/[0-9a-f]*.mp4')):
    c = os.path.basename(p)[:-4]
    if c not in tel: continue
    raw = subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', p, '-ac', '1', '-ar', str(SR), '-f', 's16le', '-'], capture_output=True).stdout
    x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    T = tel[c]; n = len(T)
    win = 4096; hop = 1600  # 0.1 s
    f = np.fft.rfftfreq(win, 1 / SR)
    cand = np.arange(150, 1100, 2.0)
    pitch = []
    for i in range(n):
        a = int(i * hop) - win // 2
        seg = x[max(a, 0):max(a, 0) + win]
        if len(seg) < win: seg = np.pad(seg, (0, win - len(seg)))
        S = np.abs(np.fft.rfft(seg * np.hanning(win)))
        S = np.log1p(S / (S.mean() + 1e-9))
        # harmonic sum over 4 harmonics
        hs = sum(np.interp(cand * h, f, S) for h in (1, 2, 3, 4))
        pitch.append(cand[hs.argmax()])
    pitch = np.array(pitch); v = T[:, 3]
    r = v / pitch
    print(c, 'n', n, 'corr(pitch,speed) %.3f' % np.corrcoef(pitch, v)[0, 1])
    print('   speed', np.round(v[::5], 0).astype(int).tolist())
    print('   pitch', np.round(pitch[::5], 0).astype(int).tolist())
    print('   v/pitch', np.round(r[::5], 3).tolist())
