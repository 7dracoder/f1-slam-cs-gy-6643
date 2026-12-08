"""Refine visual odometry sequences using trajectory and distance losses on Modal."""
from pathlib import Path

import modal

app = modal.App("f1-temporal-motion")
volume = modal.Volume.from_name("f1data")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch", "numpy", "pandas", "scipy")
         .env({"OMP_NUM_THREADS": "3", "OPENBLAS_NUM_THREADS": "1"}))
img = (image.add_local_python_source("odometry_calibration")
       .add_local_file(Path(__file__).with_name("train.csv"), "/inputs/train.csv"))


@app.function(image=img, volumes={"/data": volume}, gpu="L4", cpu=5,
              memory=16384, timeout=3600)
def train():
    import json

    import numpy as np
    import pandas as pd
    import torch
    from torch import nn
    from torch.nn import functional as F

    from odometry_calibration import (convert_motion, load_models,
                                      motion_features, path_error, true_motion)

    torch.manual_seed(274)
    root = Path("/data")
    result = root / "temporal-motion"
    result.mkdir(exist_ok=True)
    versions, gaps = load_models(root, "train")
    t = pd.read_csv("/inputs/train.csv").set_index("clip_id")
    truth = np.load(root / "tel10.npy", allow_pickle=True).item()
    ids = sorted(set.intersection(set(gaps), *(set(v) for v in versions)))
    data = []
    for clip in ids:
        x, base, _ = motion_features(clip, versions, gaps)
        target = true_motion(truth[clip])
        n = min(len(x), len(target))
        data.append((x[:n], base[:n], target[:n]))

    size = max(160, max(len(x) for x, _, _ in data))
    width = data[0][0].shape[1]

    def batchify(samples, with_target):
        x = np.zeros((len(samples), size, width), np.float32)
        base = np.zeros((len(samples), size, 3), np.float32)
        target = base.copy()
        mask = np.zeros((len(samples), size), np.bool_)
        for i, (xi, bi, yi) in enumerate(samples):
            n = len(xi)
            x[i, :n], base[i, :n], mask[i, :n] = xi, bi, True
            if with_target:
                target[i, :n] = yi
        return tuple(torch.from_numpy(a).cuda() for a in (x, base, target, mask))

    x, base, target, mask = batchify(data, True)
    mu = x[mask].mean(0)
    std = x[mask].std(0).clamp_min(1e-5)
    limit = torch.tensor([0.45, 0.16, 0.019], device="cuda")
    fraction = torch.linspace(0.25, 0.75, 6, device="cuda")

    class ResidualBlock(nn.Module):
        def __init__(self, dilation):
            super().__init__()
            self.layer = nn.Sequential(nn.Conv1d(64, 64, 5, padding=2*dilation, dilation=dilation),
                                       nn.GroupNorm(8, 64), nn.GELU(), nn.Dropout(0.12))

        def forward(self, x):
            return x + 0.5 * self.layer(x)

    def build():
        model = nn.Sequential(nn.Conv1d(width, 64, 1), nn.GELU(),
                              *(ResidualBlock(d) for d in (1, 2, 4, 8)),
                              nn.Conv1d(64, 3, 1)).cuda()
        torch.nn.init.zeros_(model[-1].weight)
        torch.nn.init.zeros_(model[-1].bias)
        return model

    def predict(model, a, b, m):
        inp = (((a - mu) / std) * m.unsqueeze(-1)).transpose(1, 2)
        correction = limit * model(inp).transpose(1, 2).tanh()
        return (b + correction) * m.unsqueeze(-1)

    def waypoints(motion, mask_):
        d, lateral, yaw = motion.unbind(-1)
        forward = (d.square() - lateral.square()).clamp_min(0.05).sqrt() * mask_
        direction = F.pad(yaw.cumsum(dim=1), (1, 0))[:, :-1]
        steps = torch.complex(forward, lateral) * torch.polar(torch.ones_like(direction), direction)
        trajectory = F.pad(steps.cumsum(dim=1), (1, 0))
        times = mask_.sum(dim=1, keepdim=True) * fraction
        index = times.long()
        before = trajectory.gather(1, index)
        after = trajectory.gather(1, index + 1)
        coords = before + (after - before) * (times - index)
        return coords - coords.mean(-1, keepdim=True)

    def fit(indices):
        model = build()
        opt = torch.optim.AdamW(model.parameters(), lr=0.0014, weight_decay=0.02)
        for epoch in range(36):
            model.train()
            shuffle = indices[torch.randperm(len(indices), device="cuda")]
            for rows in shuffle.split(48):
                m = mask[rows]
                p = predict(model, x[rows], base[rows], m)
                q = target[rows]
                pp, qq = waypoints(p, m), waypoints(q, m)
                fit_scale = (pp.conj() * qq).sum(-1) / pp.abs().square().sum(-1).clamp_min(1e-6)
                shape = (((pp * fit_scale[:, None] - qq).abs().square().mean(-1) + 1e-4).sqrt()
                         / qq.diff(dim=-1).abs().sum(-1).clamp_min(5))
                span_error = (p[:, :, 0] - q[:, :, 0]).sum(-1).abs()
                focused = F.smooth_l1_loss(p[m] / limit, q[m] / limit, beta=0.4)
                loss = 2.5 * shape.mean() + (span_error / 60).mean() * 0.20 + 0.16 * focused
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        return model.eval()

    groups = t.loc[ids].track.to_numpy()
    circuits = sorted(set(groups))
    folds = [circuits[i::5] for i in range(5)]
    predictions = {}
    scores = {0.0: [], 0.5: [], 1.0: []}
    for fold, tracks in enumerate(folds):
        chosen = np.isin(groups, tracks)
        train_ids = torch.from_numpy(np.flatnonzero(~chosen)).cuda()
        test_ids = np.flatnonzero(chosen)
        model = fit(train_ids)
        with torch.inference_mode():
            index = torch.from_numpy(test_ids).cuda()
            test = predict(model, x[index], base[index], mask[index]).cpu().numpy()
        for i, p in zip(test_ids, test):
            _, baseline, target_ = data[i]
            p = p[:len(baseline)]
            predictions[ids[i]] = convert_motion(p)
            for w in scores:
                mix = w * p + (1 - w) * baseline
                err = abs(mix[:, 0].sum() - target_[:, 0].sum())
                path = max(0.0, 1 - path_error(mix, target_) / 0.2)
                scores[w].append((float(err), float(path)))
        print("validated fold", fold + 1, tracks, flush=True)
    report = {w: np.mean(s, axis=0).tolist() for w, s in scores.items()}
    print("mean span error, path score", report, flush=True)
    (result / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    np.save(result / "training.npy", predictions)
    final = fit(torch.arange(len(ids), device="cuda"))
    torch.save({"model": final.state_dict(), "mean": mu, "std": std}, result / "model.pt")
    versions, gaps = load_models(root, "validation")
    validation_ids = sorted(set.intersection(set(gaps), *(set(v) for v in versions)))
    val = {}
    with torch.inference_mode():
        for start in range(0, len(validation_ids), 128):
            clips = validation_ids[start:start + 128]
            data_val = [motion_features(c, versions, gaps) for c in clips]
            aa, bb, _, mm = batchify(data_val, False)
            pp = predict(final, aa, bb, mm).cpu().numpy()
            for clip, predicted, sample in zip(clips, pp, data_val):
                val[clip] = convert_motion(predicted[:len(sample[0])])
    np.save(result / "validation.npy", val)
    volume.commit()
    return report


@app.local_entrypoint()
def main():
    print(train.remote())
