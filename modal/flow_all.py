"""Extract image-motion features from competition frames stored on Modal."""
from pathlib import Path

import modal

app = modal.App("f1-flow-all")
volume = modal.Volume.from_name("f1data")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy", "opencv-python-headless", "pandas")
         .env({"OPENBLAS_NUM_THREADS": "1"}))


def clip_flow(frames):
    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    images = [cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_GRAYSCALE)
              for frame in frames]
    height, width = images[0].shape
    focal = 980.0 * width / 1920.0
    regions = [
        (0.04, 0.46, 0.025, 0.975),
        (0.31, 0.58, 0.03, 0.97),
        (0.48, 0.73, 0.0, 0.32),
        (0.48, 0.73, 0.68, 1.0),
        (0.13, 0.52, 0.12, 0.86),
    ]
    masks = []
    for top, bottom, left, right in regions:
        mask = np.zeros((height, width), np.uint8)
        mask[int(height * top):int(height * bottom),
             int(width * left):int(width * right)] = 255
        masks.append(mask)

    def fit(a, b):
        found = []
        for mask in masks:
            corners = cv2.goodFeaturesToTrack(a, 90, 0.012, 5, mask=mask)
            if corners is not None:
                found.extend(corners[:, 0])
        if len(found) < 8:
            return np.zeros(7 * len(masks), dtype=np.float32)
        first = np.unique(np.asarray(found), axis=0).reshape(-1, 1, 2)
        params = {"winSize": (19, 19), "maxLevel": 3}
        second, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, first, None, **params)
        if second is None:
            return np.zeros(7 * len(masks), dtype=np.float32)
        back, check, _ = cv2.calcOpticalFlowPyrLK(b, a, second, None, **params)
        if back is None:
            return np.zeros(7 * len(masks), dtype=np.float32)
        good = (ok.ravel() != 0) & (check.ravel() != 0)
        good &= np.linalg.norm(first[:, 0] - back[:, 0], axis=1) < 1.1
        first, second = first[good, 0], second[good, 0]
        dx, dy = ((second - first) / focal).T
        xx, yy = ((first - [width * 0.5, height * 0.5]) / focal).T
        pix = np.clip(first.astype(int), [0, 0], [width - 1, height - 1])
        out = []
        for mask in masks:
            select = mask[pix[:, 1], pix[:, 0]] > 0
            n = select.sum()
            if n < 6:
                out.extend([0, 0, 0, 0, 0, 0, n])
                continue
            x, y = xx[select], yy[select]
            design = np.column_stack([np.ones(n), x, y])
            design_x = design.copy()
            design_x[:, 0] += x**2
            obsx, obsy = dx[select], dy[select]
            wt = np.ones(n)
            for _ in range(4):
                px = np.linalg.lstsq(design_x * wt[:, None], obsx * wt, rcond=0.015)[0]
                py = np.linalg.lstsq(design * wt[:, None], obsy * wt, rcond=0.015)[0]
                resid = np.hypot(design_x @ px - obsx, design @ py - obsy)
                wt = 1 / np.sqrt(1 + (resid / max(np.median(resid), 0.0025))**2)
            out.extend([*px, *py, n])
        return np.asarray(out, np.float32)

    return np.array([fit(a, b) for a, b in zip(images, images[1:])], np.float32)


@app.function(cpu=2, memory=4096, image=image, volumes={"/data": volume},
              timeout=1800, max_containers=28)
def extract(split, name, selected):
    import pickle

    b = Path("/data/frames") / split / name
    selected = set(selected) if selected else None
    with b.open("rb") as stream:
        clips = pickle.load(stream)
    return {clip: clip_flow(frames) for clip, frames in clips.items()
            if selected is None or clip in selected}


@app.function(image=image, volumes={"/data": volume}, timeout=7200, cpu=2, memory=6144)
def extract_split(split, clips):
    import numpy as np

    files = sorted(Path(e.path).name for e in volume.listdir(f"/frames/{split}")
                   if e.path.endswith(".pkl") and not e.path.endswith("99999.pkl"))
    output = {}
    for i, mapping in enumerate(extract.starmap((split, file, clips) for file in files)):
        output.update(mapping)
        if i % 20 == 0:
            print(split, i, len(output), flush=True)
    save = Path("/data/flow_all")  # own copy: never overwrite the user's /data/flow outputs
    save.mkdir(exist_ok=True)
    np.save(save / f"{split}.npy", output, allow_pickle=True)
    volume.commit()
    return len(output)


@app.local_entrypoint()
def main(split: str = "train", clips: str = ""):
    import json

    ids = json.loads(Path(clips).read_text()) if clips else []
    print(extract_split.remote(split, ids))
