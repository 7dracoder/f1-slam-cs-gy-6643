"""Verify same-lap clip pairs by their engine audio: one lap's audio is one waveform, so sister clips have identical
band-energy sequences over the overlap. For each (query split, query clip, train clip, frame offset) pair, scan lags
around offset*5 (50 Hz audio frames) and return the best normalised correlation and its lag (20 ms resolution).
Input /data/ls/pairs_{tag}.npy (list of tuples); output /data/ls/amatch_{tag}.npy."""
import modal
app = modal.App("f1amatch")
vol = modal.Volume.from_name("f1data")
img = modal.Image.debian_slim(python_version="3.11").pip_install("numpy")


def load(split):
    import glob, numpy as np
    S = {}
    for f in sorted(glob.glob(f"/data/audio/{split}/*.npz")):
        z = np.load(f); o = 0
        for c, n in zip(z["ids"], z["counts"]): S[str(c)] = z["spec"][o:o + n]; o += n
    return S


@app.function(image=img, volumes={"/data": vol}, cpu=8, memory=32768, timeout=3600)
def run(tag: str):
    import numpy as np
    pairs = np.load(f"/data/ls/pairs_{tag}.npy", allow_pickle=True)
    TR = load("train"); Q = TR if tag.startswith("sim") else load("validation")
    out = []
    for qs, qc, tc_, off in pairs:
        a = Q.get(qc); b = TR.get(tc_)
        if a is None or b is None: out.append((qc, tc_, off, np.nan, 0, 0)); continue
        a = a.astype(np.float32); b = b.astype(np.float32)
        a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
        best = (-1, 0, 0)
        for lag in range(int(off) * 5 - 12, int(off) * 5 + 13):
            # query frame i <-> train frame i + lag
            i0 = max(0, -lag); i1 = min(len(a), len(b) - lag)
            if i1 - i0 < 50: continue
            x = a[i0:i1]; y = b[i0 + lag:i1 + lag]
            r = (x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum() + 1e-9)
            if r > best[0]: best = (r, lag, i1 - i0)
        out.append((qc, tc_, off, best[0], best[1], best[2]))
    np.save(f"/data/ls/amatch_{tag}.npy", np.array(out, dtype=object), allow_pickle=True); vol.commit()
    return len(out)


@app.local_entrypoint()
def main(tag: str = "sim"):
    print(run.remote(tag))


@app.function(image=img, volumes={"/data": vol}, cpu=8, memory=32768, timeout=3600)
def wide(tag: str, part: int, nparts: int, win: int = 60):
    """candidate pairs with a predicted 50 Hz lag; scan lag0 +- win with FFT cross-correlation (sum over bands)."""
    import numpy as np
    pairs = np.load(f"/data/ls/cands_{tag}.npy", allow_pickle=True)[part::nparts]
    TR = load("train"); Q = TR if tag == "sim" else load("validation")
    out = []
    for qs, qc, tc_, lag0 in pairs:
        a = Q.get(qc); b = TR.get(tc_)
        if a is None or b is None: continue
        a = a.astype(np.float32); b = b.astype(np.float32)
        a = (a - a.mean(1, keepdims=True)); b = (b - b.mean(1, keepdims=True))
        best = (-1.0, 0)
        for lag in range(int(lag0) - win, int(lag0) + win + 1, 1):
            i0 = max(0, -lag); i1 = min(len(a), len(b) - lag)
            if i1 - i0 < 60: continue
            x = a[i0:i1]; y = b[i0 + lag:i1 + lag]
            r = float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum() + 1e-9))
            if r > best[0]: best = (r, lag)
        if best[0] > 0.8: out.append((qc, tc_, 0, best[0], best[1], 0))
    np.save(f"/data/ls/wide_{tag}_{part}.npy", np.array(out, dtype=object), allow_pickle=True); vol.commit()
    return len(out)


@app.local_entrypoint()
def widemain(tag: str = "val", n: int = 16):
    print(list(wide.starmap([(tag, i, n) for i in range(n)])))


def xcorr_best(a, b, lag0, win):
    """exact normalised correlation over the overlap for lags lag0-win..lag0+win (query i <-> train i+lag), via FFT."""
    import numpy as np
    na, nb = len(a), len(b); n = 1 << int(np.ceil(np.log2(na + nb)))
    FA = np.fft.rfft(a, n, axis=0); FB = np.fft.rfft(b, n, axis=0)
    cc = np.fft.irfft((np.conj(FA) * FB).sum(1), n)  # cc[lag] = sum_i a[i].b[i+lag] (lag mod n)
    ea = np.concatenate([[0], np.cumsum((a * a).sum(1))]); eb = np.concatenate([[0], np.cumsum((b * b).sum(1))])
    best = (-1.0, 0)
    for lag in range(lag0 - win, lag0 + win + 1):
        i0 = max(0, -lag); i1 = min(na, nb - lag)
        if i1 - i0 < 60: continue
        num = cc[lag % n]; den = np.sqrt((ea[i1] - ea[i0]) * (eb[i1 + lag] - eb[i0 + lag])) + 1e-9
        r = num / den
        if r > best[0]: best = (float(r), lag)
    return best


@app.function(image=img, volumes={"/data": vol}, cpu=8, memory=32768, timeout=3600)
def fast(tag: str, part: int, nparts: int, win: int = 30):
    import numpy as np
    from concurrent.futures import ProcessPoolExecutor
    pairs = np.load(f"/data/ls/cands_{tag}.npy", allow_pickle=True)[part::nparts]
    TR = load("train"); Q = TR if tag == "sim" else load("validation")
    prep = lambda x: (lambda y: y - y.mean(1, keepdims=True))(x.astype(np.float32))
    cacheq = {}; cachet = {}
    out = []
    for qs, qc, tc_, lag0 in pairs:
        if qc not in Q or tc_ not in TR: continue
        a = cacheq.get(qc)
        if a is None: a = cacheq[qc] = prep(Q[qc])
        b = cachet.get(tc_)
        if b is None: b = cachet[tc_] = prep(TR[tc_])
        r, lag = xcorr_best(a, b, int(lag0), win)
        if r > 0.8: out.append((qc, tc_, 0, r, lag, 0))
    np.save(f"/data/ls/fast_{tag}_{part}.npy", np.array(out, dtype=object), allow_pickle=True); vol.commit()
    return len(out)
