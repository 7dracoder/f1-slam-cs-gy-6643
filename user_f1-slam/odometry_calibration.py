"""Train a clip-grouped odometry calibrator using predictions from existing Modal models."""
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
app = modal.App("f1-odometry-calibration")
volume = modal.Volume.from_name("f1data")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy", "pandas", "scipy", "scikit-learn", "joblib")
         .env({"OMP_NUM_THREADS": "6", "OPENBLAS_NUM_THREADS": "1"})
         .add_local_file(ROOT / "train.csv", "/inputs/train.csv"))


def load_models(data, split):
    import numpy as np

    def load(name):
        return np.load(data / name, allow_pickle=True).item()

    if split == "train":
        return [load(f"vo_train_{tag}.npy") for tag in ("b", "t", "t2x")], load("vo2_train.npy")
    versions = []
    for tag in ("b", "t", "t2x"):
        merged = {}
        for shard in range(8):
            merged.update(load(f"vo_validation_{tag}{shard}.npy"))
        versions.append(merged)
    two_gap = {}
    for shard in range(8):
        two_gap.update(load(f"vo2_validation_{shard}.npy"))
    return versions, two_gap


def motion_features(clip, versions, two_gap, optical_flow=None):
    import numpy as np
    from scipy.ndimage import uniform_filter1d

    single, multiple = two_gap[clip]
    estimates = [*(version[clip] for version in versions), single]
    n = min(map(len, estimates))
    estimates = np.stack([estimate[:n] for estimate in estimates], axis=1)
    speed = np.linalg.norm(estimates[:, :, :2], axis=2)
    lateral = estimates[:, :, 1]
    turn = estimates[:, :, 2]
    signal = np.stack([speed, lateral, turn], axis=-1)
    base = np.median(signal, axis=1)
    # Each five-step prediction is centered 2 steps after its starting frame.
    gap_index = np.clip(np.arange(n) - 2, 0, len(multiple) - 1)
    gap = multiple[gap_index]
    gap_signal = np.stack([np.linalg.norm(gap[:, :2], axis=1), gap[:, 1], gap[:, 2]], axis=1) / 5
    result = [signal.reshape(n, -1), gap_signal]
    for window in (3, 9, 23):
        result.append(uniform_filter1d(signal, window, axis=0).reshape(n, -1))
        result.append(uniform_filter1d(gap_signal, window, axis=0))
    result += [np.broadcast_to(base.mean(axis=0), base.shape),
               np.broadcast_to(base.std(axis=0), base.shape),
               np.arange(n)[:, None] / n, np.full((n, 1), n)]
    if optical_flow is not None:
        flow = optical_flow[clip]
        frame = np.minimum(np.arange(n), len(flow) - 1)
        sequence = flow[frame]
        result.extend([sequence, uniform_filter1d(sequence, 5, axis=0),
                       uniform_filter1d(sequence, 15, axis=0)])
    return np.concatenate(result, axis=1).astype("float32"), base, estimates[:, 0]


def true_motion(telemetry):
    import numpy as np

    dx, dy = np.diff(telemetry[:, :2], axis=0).T
    heading = np.unwrap(np.deg2rad(telemetry[:, 2]))
    lateral = -np.sin(heading[:-1]) * dx + np.cos(heading[:-1]) * dy
    return np.stack([np.hypot(dx, dy), lateral, np.diff(heading)], axis=1)


def convert_motion(signal):
    import numpy as np

    distance, lateral, heading = signal.T
    lateral = np.clip(lateral, -0.5 * distance, 0.5 * distance)
    forward = np.sqrt(np.maximum(distance**2 - lateral**2, 0))
    return np.stack([forward, lateral, heading], axis=1).astype("float32")


def path_error(prediction, target):
    import numpy as np

    def path(signal):
        m = convert_motion(signal)
        yaw = np.r_[0, np.cumsum(m[:-1, 2])]
        pos = np.r_[0, np.cumsum((m[:, 0] + 1j * m[:, 1]) * np.exp(1j * yaw))]
        grid = np.linspace(0.25, 0.75, 6) * len(m)
        points = np.interp(grid, np.arange(len(pos)), pos)
        return points - points.mean()

    p, q = path(prediction), path(target)
    transform = np.vdot(p, q) / max(np.vdot(p, p).real, 1e-9)
    error = np.sqrt(np.mean(np.abs(p * transform - q)**2))
    return error / max(np.linalg.norm(np.diff(q), ord=1), 5)


@app.function(image=image, volumes={"/data": volume}, cpu=6, memory=12288, timeout=3600)
def calibrate(with_flow: bool = False, holdout_only: bool = False):
    import json
    import unicodedata

    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold

    data = Path("/data")
    output = data / ("flow-calibration" if with_flow else "calibration")
    output.mkdir(exist_ok=True)
    labels = pd.read_csv("/inputs/train.csv").set_index("clip_id")
    telemetry = np.load(data / "tel10.npy", allow_pickle=True).item()
    versions, two_gap = load_models(data, "train")
    ids = sorted(set.intersection(set(two_gap), *(set(v) for v in versions)))
    flow = np.load(data / "flow/train.npy", allow_pickle=True).item() if with_flow else None
    if flow is not None and set(ids) - set(flow):
        raise ValueError("Optical flow extraction did not complete for all training clips.")
    clips = []
    for clip in ids:
        features, base, original = motion_features(clip, versions, two_gap, flow)
        target = true_motion(telemetry[clip])
        n = min(len(target), len(base))
        raw = np.column_stack([np.linalg.norm(original[:, :2], axis=1), original[:, 1:]])
        clips.append((features[:n], base[:n], target[:n], raw[:n]))

    def fit(indices):
        x = np.concatenate([clips[i][0] for i in indices])
        y = np.concatenate([clips[i][2] - clips[i][1] for i in indices])
        return [HistGradientBoostingRegressor(max_iter=170, max_leaf_nodes=23,
                                              l2_regularization=3, min_samples_leaf=100,
                                              random_state=182).fit(x, y[:, j])
                for j in range(3)]

    def predict(models, features, base):
        return base + np.column_stack([model.predict(features) for model in models])

    groups = labels.loc[ids, "track"].map(lambda s: unicodedata.normalize("NFC", s))
    metrics = {}
    cross_fitted = {}
    for train, test in GroupKFold(n_splits=5).split(ids, groups=groups):
        models = fit(train)
        print("held-out circuits", sorted(set(groups.iloc[test])), flush=True)
        for i in test:
            x, base, truth, raw = clips[i]
            corrected = predict(models, x, base)
            cross_fitted[ids[i]] = convert_motion(corrected)
            for name, motion in (("original", raw), ("median ensemble", base),
                                 ("calibrated", corrected), ("half calibration", (corrected + base) / 2)):
                span = abs(motion[:, 0].sum() - truth[:, 0].sum())
                path = max(0, 1 - path_error(motion, truth) / 0.2)
                metrics.setdefault(name, []).append((span, path))
    results = {name: {"mean_span_error_m": float(np.mean(np.array(rows)[:, 0])),
                      "path_score": float(np.mean(np.array(rows)[:, 1]))}
               for name, rows in metrics.items()}
    print(json.dumps(results, indent=2), flush=True)
    np.save(output / "train_crossfit.npy", cross_fitted)
    models = fit(np.arange(len(ids)))
    joblib.dump(models, output / "models.joblib")
    (output / "cross_validation.json").write_text(json.dumps(results, indent=2) + "\n")
    volume.commit()
    if holdout_only:
        return results
    versions, two_gap = load_models(data, "validation")
    if with_flow:
        flow = np.load(data / "flow/validation.npy", allow_pickle=True).item()
    val = {}
    for clip in sorted(set.intersection(set(two_gap), *(set(v) for v in versions))):
        features, base, _ = motion_features(clip, versions, two_gap, flow)
        val[clip] = convert_motion(predict(models, features, base))
    if len(val) != 10440:
        raise ValueError(f"Incomplete validation odometry: {len(val)} clips")
    np.save(output / "validation.npy", val)
    volume.commit()
    return results


@app.local_entrypoint()
def main(with_flow: bool = False, holdout_only: bool = False):
    print(calibrate.remote(with_flow, holdout_only))


@app.function(image=image, volumes={"/data": volume}, cpu=6, memory=12288, timeout=3600)
def apply_flow():
    import joblib
    import numpy as np

    data = Path("/data")
    output = data / "flow-calibration"
    models = joblib.load(output / "models.joblib")
    optical = np.load(data / "flow/validation.npy", allow_pickle=True).item()
    versions, multi_gap = load_models(data, "validation")
    ids = set.intersection(set(multi_gap), set(optical), *(set(v) for v in versions))
    if len(ids) != 10440:
        raise ValueError(f"Incomplete validation predictions: {len(ids)} clips")
    result = {}
    for clip in sorted(ids):
        x, base, _ = motion_features(clip, versions, multi_gap, optical)
        corrections = np.column_stack([m.predict(x) for m in models])
        result[clip] = convert_motion(base + corrections)
    np.save(output / "validation.npy", result, allow_pickle=True)
    volume.commit()
    return len(result)


@app.local_entrypoint()
def flow_inference():
    print(apply_flow.remote())
