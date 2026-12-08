from pathlib import Path
import numpy as np

root = Path.cwd()
ssd = Path("/Volumes/T9/f1-work")
out = ssd / "experiments"
old = Path.home() / ".kiro/crew/workspace-member-cv-work/f1"

def read(path):
    return np.load(path, allow_pickle=True).item()

def combine(files):
    data = {}
    for file in files:
        data.update(read(file))
    return data

for split in ["training", "validation"]:
    raw = read(out / f"calibration-{split}.npy")
    if split == "training":
        models = [read(root / "vo_train_b.npy"), read(ssd / "vot/vo_train_t.npy"),
                  read(out / "vo_train_t2x.npy")]
        pair = read(ssd / "vo2/vo2_train.npy")
    else:
        models = [read(root / "vo_validation_b.npy"), combine(sorted((ssd / "vot").glob("vo_validation_t[0-7].npy"))),
                  combine(sorted((ssd / "vot").glob("vo_validation_t2x[0-7].npy")))]
        pair = read(ssd / "vo2/vo2_validation.npy")
    blended = {}
    for clip, corrected in raw.items():
        others = [*(model[clip] for model in models), pair[clip][0]]
        n = min([len(corrected), *map(len, others)])
        estimates = np.stack([motion[:n] for motion in others])
        typical = np.median(estimates, axis=0)
        # Give the calibration more weight on forward distance than on yaw or lateral motion.
        blended[clip] = (typical + (corrected[:n] - typical) * np.array([0.5, 0.25, 0.25])).astype("float32")
    np.save(out / f"motion-{split}.npy", blended, allow_pickle=True)
    print(split, len(blended))
