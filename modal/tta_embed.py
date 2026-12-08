"""Camera-height test-time adaptation: re-embed validation frames with place3 using a crop that starts lower
(top offset, fraction of the frame height), then kNN against the normal train embeddings (emb5).
Output /data/knn5s{tag}_v1.npz with vid, vc, vI, vS, tid, tc (same layout as knn5_v1)."""
import modal
import placerec3 as P
app = modal.App("f1tta")
img = P.img.add_local_python_source("placerec3")
vol = P.vol


@app.cls(image=img, volumes={"/data": vol}, gpu="L4", timeout=3600, max_containers=8, cpu=8)
class E:
    @modal.enter()
    def load(self):
        import torch
        M = P.build(); self.m = M(1); self.m.load_state_dict(torch.load("/data/place3.pt"), strict=False)
        self.m = self.m.cuda().half().eval()

    @modal.method()
    def run(self, name: str, top: float, tag: str):
        import os, pickle, io, numpy as np, torch
        from PIL import Image
        from concurrent.futures import ThreadPoolExecutor
        outp = f"/data/emb5s{tag}/validation/{name[:-4]}.npz"
        if os.path.exists(outp): return 0
        d = pickle.load(open(f"/data/frames/validation/{name}", "rb"))
        mean = np.array([0.485, 0.456, 0.406], np.float32); std = np.array([0.229, 0.224, 0.225], np.float32)

        def prep(b):
            im = Image.open(io.BytesIO(b)).convert("RGB"); w, h = im.size
            hh = int(h * P.CROP); t0 = int(top * h)
            im = im.crop((0, t0, w, t0 + hh)).resize((P.RW, P.RH), Image.BILINEAR)
            return ((np.asarray(im, np.float32) / 255 - mean) / std).transpose(2, 0, 1)
        ids, counts, frames = [], [], []
        for k, v in d.items(): ids.append(k); counts.append(len(v)); frames += v
        with ThreadPoolExecutor(8) as ex: arr = list(ex.map(prep, frames))
        outs = []
        with torch.no_grad():
            for i in range(0, len(arr), 256):
                outs.append(self.m.emb(torch.from_numpy(np.stack(arr[i:i + 256])).cuda().half()).float().cpu().numpy().astype(np.float16))
        os.makedirs(os.path.dirname(outp), exist_ok=True)
        np.savez(outp, ids=np.array(ids), counts=np.array(counts), emb=np.concatenate(outs)); vol.commit()
        return len(ids)


@app.function(image=img, volumes={"/data": vol}, gpu="L4", timeout=3600, memory=65536)
def knn(tag: str):
    import numpy as np, torch, glob

    def load(path):
        ids, counts, embs = [], [], []
        for f in sorted(glob.glob(path)):
            if f.endswith("99999.npz"): continue
            z = np.load(f); ids += list(z["ids"]); counts += list(z["counts"]); embs.append(z["emb"])
        return ids, np.array(counts), np.concatenate(embs)
    tid, tc, te = load("/data/emb5/train/*.npz"); vid, vc, ve = load(f"/data/emb5s{tag}/validation/*.npz")
    F = torch.nn.functional
    T = F.normalize(torch.from_numpy(te).cuda().float(), dim=1).half(); V = F.normalize(torch.from_numpy(ve).cuda().float(), dim=1).half()
    I, S = [], []
    for i in range(0, len(V), 1024):
        v, ix = (V[i:i + 1024] @ T.T).topk(32, dim=1); I.append(ix.int().cpu().numpy()); S.append(v.float().cpu().numpy())
    np.savez(f"/data/knn5s{tag}_v1.npz", tid=np.array(tid), tc=tc, vid=np.array(vid), vc=vc, vI=np.concatenate(I), vS=np.concatenate(S).astype(np.float16))
    vol.commit(); return len(vid)


@app.local_entrypoint()
def main(top: float = 0.03, tag: str = "3"):
    files = sorted(e.path.split("/")[-1] for e in vol.listdir("/frames/validation") if e.path.endswith(".pkl") and not e.path.endswith("99999.pkl"))
    print(sum(E().run.starmap([(f, top, tag) for f in files])))
    print(knn.remote(tag))
