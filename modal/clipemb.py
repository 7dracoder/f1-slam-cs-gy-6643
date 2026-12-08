"""Per-clip mean DINOv2 embedding (emb v1, full frame: dominated by the car body) for train and validation,
to cluster clips by car/team. Output /data/clipemb.npz: ids, split, emb (n, 1536) float16."""
import modal
app = modal.App("f1clipemb")
vol = modal.Volume.from_name("f1data")
img = modal.Image.debian_slim(python_version="3.11").pip_install("numpy")


@app.function(image=img, volumes={"/data": vol}, cpu=4, memory=16384, timeout=3600)
def run():
    import glob, numpy as np
    ids, sp, E = [], [], []
    for split in ("train", "validation"):
        for f in sorted(glob.glob(f"/data/emb/{split}/*.npz")):
            if f.endswith("99999.npz"): continue
            z = np.load(f); o = 0; e = z["emb"].astype(np.float32)
            for c, n in zip(z["ids"], z["counts"]):
                x = e[o:o + n]; o += n
                x = np.concatenate([x[:, :768] / np.linalg.norm(x[:, :768], axis=1, keepdims=True),
                                    x[:, 768:] / np.linalg.norm(x[:, 768:], axis=1, keepdims=True)], 1)
                ids.append(str(c)); sp.append(split); E.append(x.mean(0).astype(np.float16))
    np.savez("/data/clipemb.npz", ids=np.array(ids), split=np.array(sp), emb=np.stack(E)); vol.commit()
    return len(ids)


@app.local_entrypoint()
def main():
    print(run.remote())
