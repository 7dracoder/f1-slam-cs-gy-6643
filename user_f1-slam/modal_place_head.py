"""Learn unseen-circuit place signatures from independently agreeing placements on Modal."""
from pathlib import Path

import modal

app = modal.App("f1-place-head")
volume = modal.Volume.from_name("f1data")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch", "numpy", "pandas", "scipy")
         .env({"OMP_NUM_THREADS": "3", "OPENBLAS_NUM_THREADS": "1"}))


@app.function(image=image, gpu="L4", cpu=6, memory=24576,
              volumes={"/data": volume}, timeout=3600)
def place_head(anchor_rows, clip_ids, routes, mode):
    import zlib

    import numpy as np
    import pandas as pd
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(192)
    np.random.seed(192)
    root = Path("/data")
    subdir = "validation" if mode == "val" else "train"
    hold_in = set(clip_ids)
    anchors = {row["clip_id"]: row for row in anchor_rows}
    names = sorted(routes)
    lengths = {name: routes[name][-1] for name in names}
    step = 12.0
    class_starts = {}
    class_pos, class_track = [], []
    for i, name in enumerate(names):
        class_starts[name] = len(class_pos)
        points = np.arange(0, lengths[name] + step, step)
        class_pos.extend(points.tolist())
        class_track.extend([i] * len(points))
    class_pos = np.asarray(class_pos)
    class_track = np.asarray(class_track)
    embedding = {}
    for file in sorted((root / "emb2" / subdir).glob("*.npz")):
        with np.load(file) as data:
            offsets = np.r_[0, np.cumsum(data["counts"])]
            array = data["emb"]
            for j, c in enumerate(data["ids"]):
                if c in hold_in:
                    embedding[c] = array[offsets[j]:offsets[j + 1]][::2].copy()
    needed = set(clip_ids) - set(embedding)
    if needed:
        raise ValueError(f"Missing embeddings for {len(needed)} clips")
    clip_folds = {c: zlib.crc32(c.encode()) % 5 for c in clip_ids}
    features, labels, weights, splits = [], [], [], []
    for c, row in anchors.items():
        if c not in embedding:
            continue
        name = row["track"]
        n = len(embedding[c])
        station = np.interp(np.linspace(0, 1, n), np.r_[0, np.linspace(0.25, 0.75, 6), 1.0],
                            np.r_[row["start"], row["samples"], row["end"]])
        label = np.rint(station / step).astype(int) + class_starts[name]
        label = np.clip(label, class_starts[name], np.flatnonzero(class_track == names.index(name))[-1])
        features.append(embedding[c])
        labels.append(label)
        weights.append(np.full(n, row["weight"]))
        splits.append(np.full(n, clip_folds[c]))
    X = torch.from_numpy(np.concatenate(features)).cuda()
    Y = torch.from_numpy(np.concatenate(labels)).cuda().long()
    W = torch.from_numpy(np.concatenate(weights)).cuda().float()
    S = torch.from_numpy(np.concatenate(splits)).cuda()
    print(mode, len(anchors), len(embedding), len(X), X.shape[1], flush=True)
    prediction = []
    outputs = root / "place-head"
    outputs.mkdir(exist_ok=True)
    for fold in range(5):
        train = torch.where(S != fold)[0]
        model = nn.Sequential(nn.LayerNorm(X.shape[1]), nn.Linear(X.shape[1], 384),
                              nn.GELU(), nn.Dropout(0.22),
                              nn.Linear(384, 384), nn.LayerNorm(384), nn.GELU(),
                              nn.Dropout(0.15), nn.Linear(384, len(class_track))).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.015)
        for epoch in range(24):
            model.train()
            shuffled = train[torch.randperm(len(train), device="cuda")]
            for block in shuffled.split(768):
                x, y = X[block].float(), Y[block]
                logits = model(x)
                logprobs = F.log_softmax(logits.float(), dim=1)
                near_left = torch.clamp(y - 1, min=0)
                near_right = torch.clamp(y + 1, max=len(class_track) - 1)
                loss = -(0.68 * logprobs.gather(1, y[:, None]).ravel()
                         + 0.16 * logprobs.gather(1, near_left[:, None]).ravel()
                         + 0.16 * logprobs.gather(1, near_right[:, None]).ravel())
                loss = (loss * W[block]).sum() / W[block].sum()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            if epoch in (7, 15, 23):
                print(mode, fold, epoch + 1, round(loss.item(), 4), flush=True)
        torch.save(model.state_dict(), outputs / f"{mode}-{fold}.pt")
        model.eval()
        for c in clip_ids:
            if clip_folds[c] != fold:
                continue
            with torch.inference_mode():
                probabilities = torch.softmax(model(torch.from_numpy(embedding[c]).to("cuda", torch.float32)) / 1.35,
                                              dim=1).cpu().numpy()
            key = f"{c}"
            prediction.append((key, probabilities.astype(np.float16)))
    np.save(outputs / f"{mode}-scores.npy", dict(prediction), allow_pickle=True)
    np.savez(outputs / f"{mode}-classes.npz", position=class_pos, track=class_track, names=names)
    volume.commit()
    return len(prediction)


@app.local_entrypoint()
def main(anchors: str, mode: str = "val"):
    import json
    job = json.loads(Path(anchors).read_text())
    print(place_head.remote(job["anchors"], job["clip_ids"], job["routes"], mode))
