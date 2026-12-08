"""Build the calibrated ensemble locally with inputs and outputs on the T9."""
import argparse
from pathlib import Path

import numpy as np


def load(path):
    return np.load(path, allow_pickle=True).item()


def read_shards(directory, pattern):
    clips = {}
    files = sorted(directory.glob(pattern))
    if len(files) != 8:
        raise ValueError(f"Expected 8 shards for {directory / pattern}. Found {len(files)}.")
    for file in files:
        data = load(file)
        if clips.keys() & data.keys():
            raise ValueError(f"Duplicate clips in {file}.")
        clips.update(data)
    return clips


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ssd", type=Path, default=Path("/Volumes/T9/f1-work"))
    args = parser.parse_args()
    ssd = args.ssd
    if not ssd.exists():
        raise FileNotFoundError(ssd)
    output = ssd / "experiments"
    for split in ("training", "validation"):
        raw = load(output / f"calibration-{split}.npy")
        if split == "training":
            models = [load(Path("vo_train_b.npy")), load(ssd / "vot/vo_train_t.npy"),
                      load(output / "vo_train_t2x.npy")]
            pair = load(ssd / "vo2/vo2_train.npy")
        else:
            models = [load(Path("vo_validation_b.npy")),
                      read_shards(ssd / "vot", "vo_validation_t[0-7].npy"),
                      read_shards(ssd / "vot", "vo_validation_t2x[0-7].npy")]
            pair = load(ssd / "vo2/vo2_validation.npy")
        blended = {}
        for clip, adjusted in raw.items():
            estimates = [*(model[clip] for model in models), pair[clip][0]]
            n = min([len(adjusted), *map(len, estimates)])
            typical = np.median(np.stack([motion[:n] for motion in estimates]), axis=0)
            blend = np.array([0.5, 0.25, 0.25])
            blended[clip] = (typical + (adjusted[:n] - typical) * blend).astype(np.float32)
        np.save(output / f"motion-{split}.npy", blended, allow_pickle=True)
        print(split, len(blended))


if __name__ == "__main__":
    main()
