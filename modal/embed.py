import modal

app = modal.App("f1embed")
vol = modal.Volume.from_name("f1data")
img = (modal.Image.debian_slim(python_version="3.11")
       .pip_install("numpy", "pillow", "torch", "torchvision", "timm"))

CROP = 0.45  # keep sky+track, drop halo and own car


@app.cls(image=img, volumes={"/data": vol}, gpu="L4", timeout=3600, max_containers=8, cpu=8)
class Emb:
    @modal.enter()
    def load(self):
        import torch
        self.m = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").cuda().half().eval()

    @modal.method()
    def run(self, split: str, name: str):
        import os, pickle, io, numpy as np, torch
        from PIL import Image
        from concurrent.futures import ThreadPoolExecutor
        outp = f"/data/emb/{split}/{name[:-4]}.npz"
        if os.path.exists(outp):
            return 0
        d = pickle.load(open(f"/data/frames/{split}/{name}", "rb"))
        mean = np.array([0.485, 0.456, 0.406], np.float32); std = np.array([0.229, 0.224, 0.225], np.float32)

        def prep(b):
            im = Image.open(io.BytesIO(b)).convert("RGB")
            w, h = im.size
            im = im.crop((0, 0, w, int(h * CROP))).resize((616, 154), Image.BILINEAR)
            return ((np.asarray(im, np.float32) / 255 - mean) / std).transpose(2, 0, 1)

        ids, counts, frames = [], [], []
        for k, v in d.items():
            ids.append(k); counts.append(len(v)); frames += v
        with ThreadPoolExecutor(8) as ex:
            arr = list(ex.map(prep, frames))
        outs = []
        with torch.no_grad():
            for i in range(0, len(arr), 256):
                x = torch.from_numpy(np.stack(arr[i:i + 256])).cuda().half()
                f = self.m.forward_features(x)
                cls = f["x_norm_clstoken"]; pt = f["x_norm_patchtokens"]
                outs.append(torch.cat([cls.float(), pt.float().mean(1)], 1).cpu().numpy().astype(np.float16))
        os.makedirs(os.path.dirname(outp), exist_ok=True)
        np.savez(outp, ids=np.array(ids), counts=np.array(counts), emb=np.concatenate(outs))
        vol.commit()
        return len(ids)


@app.local_entrypoint()
def main(split: str = "validation"):
    names = sorted(e.path.split("/")[-1] for e in vol.listdir(f"frames/{split}") if e.path.endswith(".pkl"))
    print(len(names))
    e = Emb()
    print(sum(e.run.starmap([(split, n) for n in names])))
