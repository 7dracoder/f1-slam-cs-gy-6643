"""Dense optical flow (pretrained RAFT-small, torchvision) between consecutive stored frames (0.1 s), pooled to 27x48.
Output per frames file: /data/raft/<split>/<name>.npz with ids, counts, flow (sum(n-1), 2, 27, 48) float16 (pixels at 384x216)."""
import modal

app = modal.App("f1raft")
vol = modal.Volume.from_name("f1data")
img = (modal.Image.debian_slim(python_version="3.11")
       .pip_install("numpy", "pillow", "torch", "torchvision"))


@app.cls(image=img, volumes={"/data": vol}, gpu="A10G", cpu=8, memory=32768, timeout=3600, max_containers=10)
class Raft:
    @modal.enter()
    def load(self):
        import torch
        from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
        self.m = raft_small(weights=Raft_Small_Weights.DEFAULT).cuda().eval()

    @modal.method()
    def run(self, split: str, name: str):
        import os, pickle, io, numpy as np, torch
        from PIL import Image
        from concurrent.futures import ThreadPoolExecutor
        outp = f"/data/raft/{split}/{name[:-4]}.npz"
        if os.path.exists(outp): return 0
        d = pickle.load(open(f"/data/frames/{split}/{name}", "rb"))
        ex = ThreadPoolExecutor(8)

        def prep(b):
            im = Image.open(io.BytesIO(b)).convert("RGB")
            if im.size != (384, 216): im = im.resize((384, 216), Image.BILINEAR)
            return np.asarray(im)
        ids, counts, flows = [], [], []
        for c, fs in d.items():
            ims = np.stack(list(ex.map(prep, fs)))
            x = torch.from_numpy(ims).cuda().permute(0, 3, 1, 2).float() / 127.5 - 1
            out = []
            with torch.no_grad():
                for i in range(0, len(x) - 1, 48):
                    a = x[i:i + 48][: len(x) - 1 - i]; b = x[i + 1:i + 49]
                    a = a[:len(b)]
                    f = self.m(a, b, num_flow_updates=8)[-1]
                    out.append(torch.nn.functional.avg_pool2d(f, 8).half().cpu().numpy())
            fl = np.concatenate(out) if out else np.zeros((0, 2, 27, 48), np.float16)
            ids.append(c); counts.append(len(fl)); flows.append(fl)
        os.makedirs(os.path.dirname(outp), exist_ok=True)
        np.savez(outp + ".tmp.npz", ids=np.array(ids), counts=np.array(counts), flow=np.concatenate(flows))
        os.rename(outp + ".tmp.npz", outp); vol.commit()
        return len(ids)


@app.local_entrypoint()
def main(split: str = "train", limit: int = 0):
    files = sorted(e.path.split("/")[-1] for e in vol.listdir(f"/frames/{split}") if e.path.endswith(".pkl") and not e.path.endswith("99999.pkl"))
    if limit: files = files[:limit]
    r = Raft()
    tot = 0
    for n in r.run.starmap([(split, f) for f in files], return_exceptions=True):
        if isinstance(n, int): tot += n
        else: print("ERR", n, flush=True)
    print("done", tot)
