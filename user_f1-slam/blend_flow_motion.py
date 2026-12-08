"""Blend held-out calibrated optical flow into an existing odometry prediction."""
import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    for key in ("base", "flow", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    base = np.load(args.base, allow_pickle=True).item()
    flow = np.load(args.flow, allow_pickle=True).item()
    if base.keys() != flow.keys():
        raise ValueError("The optical-flow forecasts must cover the same clips as the base forecasts.")
    result = {}
    for clip, motion in base.items():
        n = min(len(motion), len(flow[clip]))
        # Flow helped distance most on held-out circuits. Keep yaw from the image ensemble.
        weights = np.array([0.44, 0.10, 0.13], dtype=np.float32)
        merged = np.copy(motion)
        merged[:n] += (flow[clip][:n] - motion[:n]) * weights
        result[clip] = merged
    np.save(args.output, result)
    print(f"Blended optical-flow features for {len(result)} clips")


if __name__ == "__main__":
    main()
