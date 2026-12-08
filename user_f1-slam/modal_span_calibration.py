"""Fit span to the actual Kaggle target distance with circuit-grouped validation."""
import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
app = modal.App("f1-scored-span")
volume = modal.Volume.from_name("f1data")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy", "scipy", "pandas", "scikit-learn")
         .add_local_file(ROOT / "train.csv", "/inputs/train.csv")
         .add_local_dir(ROOT / "tracks", "/inputs/tracks"))


@app.function(image=image, volumes={"/data": volume}, cpu=4, memory=8192)
def fit_span(train_placement, validation_placement):
    import unicodedata

    import numpy as np
    import pandas as pd
    from sklearn.linear_model import HuberRegressor
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    root = Path("/data")
    output = root / "score-span"
    output.mkdir(exist_ok=True)
    labels = pd.read_csv("/inputs/train.csv").set_index("clip_id")
    labels.track = labels.track.map(lambda s: unicodedata.normalize("NFC", s))
    lengths = {}
    for f in Path("/inputs/tracks").glob("*.csv"):
        route = pd.read_csv(f)
        name = unicodedata.normalize("NFC", route.track.iloc[0])
        lengths[name] = np.linalg.norm(np.diff(route[["x_m", "y_m"]], axis=0), axis=1).sum()

    def load(path):
        return np.load(root / path, allow_pickle=True).item()

    def feature_vector(clip, placement, models):
        T, baseline_span = placement
        d = []
        for m in models:
            dx = m[clip]
            dist = np.linalg.norm(dx[:, :2], axis=1)
            span = dist.sum() + np.median(dist[-4:]) * max(T - len(dist) * 0.1, 0) / 0.1
            d.append(span)
        median = np.median(d)
        yaw = models[0][clip][:, 2]
        v = np.linalg.norm(models[0][clip][:, :2], axis=1)
        return [median, T, baseline_span - median, *[v - median for v in d],
                np.abs(yaw).sum(), abs(yaw.sum()), np.std(v), np.quantile(v, 0.1), np.quantile(v, 0.9)], median

    train_models = [load("flow-calibration/train_crossfit.npy"), load("temporal-motion/training.npy"),
                    load("calibration/train_crossfit.npy"), load("vo_train_t2x.npy")]
    ids = sorted(train_placement)
    x, reference = zip(*(feature_vector(c, train_placement[c], train_models) for c in ids))
    x = np.asarray(x)
    reference = np.asarray(reference)
    labels = labels.loc[ids]
    target = ((labels.fraction_end - labels.fraction_start) * labels.track.map(lengths)).to_numpy()
    correction = target - reference
    groups = labels.track.to_numpy()
    differences = {}
    for training, test in GroupKFold(5).split(x, groups=groups):
        model = make_pipeline(StandardScaler(), HuberRegressor(alpha=6.0, epsilon=1.6, max_iter=300))
        model.fit(x[training], correction[training])
        learned = reference[test] + model.predict(x[test])
        for w in (0.0, 0.33, 0.67, 1.0):
            estimated = (1 - w) * reference[test] + w * learned
            differences.setdefault(w, []).extend(np.abs(estimated - target[test]))
    metrics = {w: {"span_mae_m": float(np.mean(a)),
                   "span_score": float(np.mean(np.maximum(0, 1 - np.array(a) / 60)))}
               for w, a in differences.items()}
    print(metrics, flush=True)
    best = max(metrics, key=lambda w: metrics[w]["span_score"])
    model = make_pipeline(StandardScaler(), HuberRegressor(alpha=6.0, epsilon=1.6, max_iter=300))
    model.fit(x, correction)
    final_model = {}
    raw_4 = {}
    for i in range(8):
        raw_4.update(load(f"vo_validation_t2x{i}.npy"))
    val_models = [load("flow-calibration/validation.npy"), load("temporal-motion/validation.npy"),
                  load("calibration/validation.npy"), raw_4]
    for clip, placement in validation_placement.items():
        features, center = feature_vector(clip, placement, val_models)
        final_model[clip] = float(center + best * model.predict([features])[0])
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (output / "validation.json").write_text(json.dumps(final_model))
    volume.commit()
    return metrics


@app.local_entrypoint()
def main(data: str):
    design = json.loads(Path(data).read_text())
    print(fit_span.remote(design["training"], design["validation"]))
