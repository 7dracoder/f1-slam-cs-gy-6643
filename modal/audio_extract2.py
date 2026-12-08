"""Engine audio features: for every clip, mono 16 kHz audio -> log-magnitude STFT (win 2048, hop 320 = 20 ms,
aligned with the 50 fps video), bins 60-2000 Hz pooled to 96 log-spaced bands, float16.
Output: /data/audio2/<split>/<chunk>.npz with ids, counts, spec (sum(n), 96)."""
import modal
from extract import cdn, get, img as _img, vol, CHUNK

app = modal.App("f1audio2")
img = _img.pip_install("numpy").add_local_python_source("extract")
SR, WIN, HOP, NB = 16000, 4096, 320, 192


def bands():
    import numpy as np
    f = np.fft.rfftfreq(WIN, 1 / SR)
    edges = np.geomspace(80, 4000, NB + 1)
    return [(np.searchsorted(f, a), max(np.searchsorted(f, b), np.searchsorted(f, a) + 1)) for a, b in zip(edges[:-1], edges[1:])]


@app.function(image=img, volumes={"/data": vol}, timeout=3600, cpu=4, memory=4096, max_containers=60)
def run(split: str, ci: int, items: list):
    import subprocess, os, requests, numpy as np
    outp = f"/data/audio2/{split}/{ci:05d}.npz"
    if os.path.exists(outp): return 0
    s = requests.Session(); url = cdn(split); B = bands(); w = np.hanning(WIN).astype(np.float32)
    ids, counts, specs = [], [], []
    for cid, off, size in items:
        buf, url = get(s, url, off, off + size, split)
        p = f"/tmp/{cid}.mp4"; open(p, "wb").write(buf)
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", p, "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"], capture_output=True).stdout
        os.remove(p)
        x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
        n = max(1, len(x) // HOP)
        xp = np.pad(x, (WIN // 2, WIN // 2 + HOP))
        fr = np.lib.stride_tricks.sliding_window_view(xp, WIN)[::HOP][:n] * w
        S = np.abs(np.fft.rfft(fr, axis=1))
        E = np.stack([S[:, a:b].mean(1) for a, b in B], 1)
        ids.append(cid); counts.append(len(E)); specs.append(np.log1p(E * 100).astype(np.float16))
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    np.savez(outp + ".tmp.npz", ids=np.array(ids), counts=np.array(counts), spec=np.concatenate(specs))
    os.rename(outp + ".tmp.npz", outp); vol.commit()
    return len(ids)


@app.local_entrypoint()
def main(split: str = "train", limit: int = 0):
    import json
    idx = json.loads(b"".join(vol.read_file(f"{split}_index.json")))
    if limit: idx = idx[:limit]
    chunks = [(split, i // CHUNK, idx[i:i + CHUNK]) for i in range(0, len(idx), CHUNK)]
    tot = 0
    for r in run.starmap(chunks, return_exceptions=True):
        if isinstance(r, int): tot += r
        else: print("ERR", r, flush=True)
    print("done", tot, flush=True)
