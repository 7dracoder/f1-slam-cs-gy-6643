import modal

app = modal.App("f1cvvo")
vol = modal.Volume.from_name("f1data")
img = (modal.Image.debian_slim(python_version="3.11")
       .apt_install("libgl1", "libglib2.0-0")
       .pip_install("numpy", "opencv-python-headless", "pandas"))
F = 980 * 384 / 1920


def clip_rot(frames):
    import cv2, numpy as np
    ims = [cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_GRAYSCALE) for b in frames]
    h, w = ims[0].shape
    mask = np.zeros((h, w), np.uint8); mask[22:int(h * 0.46), :] = 255
    K = np.array([[F, 0, w / 2], [0, F, h / 2], [0, 0, 1]])
    out = []
    for a, b in zip(ims[:-1], ims[1:]):
        yaw = np.nan; pitch = np.nan; roll = np.nan; tx = np.nan; n = 0
        try:
            yaw, pitch, roll, tx, n = pair(cv2, np, a, b, mask, K)
        except cv2.error:
            pass
        out.append((yaw, pitch, roll, tx, n))
    return np.array(out, np.float32)


def pair(cv2, np, a, b, mask, K):
    yaw = np.nan; pitch = np.nan; roll = np.nan; tx = np.nan; n = 0
    if True:
        p0 = cv2.goodFeaturesToTrack(a, 400, 0.01, 6, mask=mask)
        if p0 is not None and len(p0) >= 12:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, winSize=(21, 21), maxLevel=4)
            g = st.ravel() == 1
            if g.sum() >= 12:
                dx = (p1[g, 0, 0] - p0[g, 0, 0]); x0 = p0[g, 0, 0] - K[0, 2]
                # rotation shifts all points equally; forward motion pushes them outwards (odd in x0)
                A = np.stack([np.ones_like(x0), x0], 1)
                coef = np.linalg.lstsq(A, dx, rcond=None)[0]
                r_ = dx - A @ coef; keep = np.abs(r_) < 3 * np.median(np.abs(r_)) + 1e-6
                coef = np.linalg.lstsq(A[keep], dx[keep], rcond=None)[0]
                tx = float(np.arctan(coef[0] / K[0, 0])); n = int(keep.sum())
    return yaw, pitch, roll, tx, n


@app.function(image=img, volumes={"/data": vol}, timeout=3600, cpu=2, memory=4096, max_containers=100)
def run(split: str, name: str, only: list = None):
    import pickle
    d = pickle.load(open(f"/data/frames/{split}/{name}", "rb"))
    only = set(only) if only else None
    return {c: clip_rot(fs) for c, fs in d.items() if only is None or c in only}


@app.local_entrypoint()
def main(split: str = "train"):
    import numpy as np, pandas as pd
    names = sorted(e.path.split("/")[-1] for e in vol.listdir(f"frames/{split}") if e.path.endswith(".pkl") and "99999" not in e.path)
    only = None
    if split == "train":
        t = pd.read_csv("../train.csv"); only = list(t.clip_id.sample(1500, random_state=1))
    res = {}
    for r in run.starmap([(split, n, only) for n in names]):
        res.update(r)
    np.save(f"../cvrot_{split}.npy", res, allow_pickle=True); print(len(res))
