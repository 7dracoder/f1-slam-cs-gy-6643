"""Fine-tune DINOv2-B for place recognition: CosFace over 25 m track bins, strong colour aug.
Then embed all frames -> /data/emb5/<split>/*.npz (same format as emb2)."""
import modal

app = modal.App("f1place3")
vol = modal.Volume.from_name("f1data")
img = (modal.Image.debian_slim(python_version="3.11")
       .pip_install("numpy", "pillow", "torch", "torchvision", "timm", "pandas"))
CROP = 0.37; RW, RH = 616, 126; BIN = 25.0; DIM = 256


def build():
    import torch
    class M(torch.nn.Module):
        def __init__(s, ncls):
            super().__init__()
            s.b = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
            s.p = torch.nn.Linear(768 * 2, DIM)
            s.W = torch.nn.Parameter(torch.randn(ncls, DIM) * 0.01)
        def emb(s, x):
            f = s.b.forward_features(x)
            z = torch.cat([f["x_norm_clstoken"], f["x_norm_patchtokens"].mean(1)], 1)
            return torch.nn.functional.normalize(s.p(z), dim=1)
    return M


def prep(b, aug=False):
    import io, numpy as np, random
    from PIL import Image, ImageEnhance
    im = Image.open(io.BytesIO(b)).convert("RGB"); w, h = im.size
    if aug:
        top = random.randint(0, int(0.12 * h)); hh = int(h * CROP * random.uniform(0.8, 1.2)); dx = random.randint(-24, 24); im = im.rotate(random.uniform(-3, 3), resample=Image.BILINEAR) if random.random() < 0.5 else im
        im = im.crop((max(0, dx), top, min(w, w + dx), top + hh))
        im = ImageEnhance.Brightness(im).enhance(random.uniform(0.6, 1.4))
        im = ImageEnhance.Contrast(im).enhance(random.uniform(0.6, 1.4))
        im = ImageEnhance.Color(im).enhance(random.uniform(0.3, 1.6))
        if random.random() < 0.15: im = im.convert("L").convert("RGB")
    else:
        im = im.crop((0, 0, w, int(h * CROP)))
    im = im.resize((RW, RH), Image.BILINEAR)
    mean = np.array([0.485, 0.456, 0.406], np.float32); std = np.array([0.229, 0.224, 0.225], np.float32)
    x = (np.asarray(im, np.float32) / 255 - mean) / std
    if aug and random.random() < 0.5:  # hue-ish: random channel permutation kills colour identity cues
        x = x[:, :, np.random.permutation(3)]
    return x.transpose(2, 0, 1).copy()


@app.function(image=img, volumes={"/data": vol}, gpu="A10G", cpu=16, memory=65536, timeout=6 * 3600)
def train(holdout: list, labels: dict, ncls: int, epochs: int = 2, per_epoch: int = 300000, bs: int = 64):
    """labels: clip -> (track_offset, L) ; frame label = offset + int(frac*L/BIN)"""
    import numpy as np, torch, random, time, pickle, glob
    from torch.utils.data import Dataset, DataLoader
    tel = np.load("/data/tel10.npy", allow_pickle=True).item(); ho = set(holdout)
    bufs, offs, items = [], [0], []
    for f in sorted(glob.glob("/data/frames/train/*.pkl")):
        for c, fs in pickle.load(open(f, "rb")).items():
            if c in ho or c not in labels: continue
            o, L = labels[c]; n = min(len(fs), len(tel[c]))
            for k in range(0, n, 2):
                bufs.append(fs[k]); offs.append(offs[-1] + len(fs[k]))
                items.append(o + min(int(tel[c][k, 4] * L / BIN), int(L / BIN)))
    buf = np.frombuffer(b"".join(bufs), np.uint8); offs = np.array(offs); items = np.array(items); del bufs
    print("frames", len(items), "classes used", len(set(items.tolist())), flush=True)

    class DS(Dataset):
        def __init__(s, idx): s.idx = idx
        def __len__(s): return len(s.idx)
        def __getitem__(s, i):
            j = s.idx[i]
            return prep(buf[offs[j]:offs[j + 1]].tobytes(), True), items[j]

    M = build(); m = M(ncls)
    print(m.load_state_dict(torch.load("/data/place2.pt"), strict=False))  # warm start; class weights W re-learned
    m = m.cuda()
    opt = torch.optim.AdamW([{"params": m.b.parameters(), "lr": 2e-5}, {"params": list(m.p.parameters()) + [m.W], "lr": 2e-3}], weight_decay=0.02)
    steps = epochs * per_epoch // bs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [2e-5, 2e-3], total_steps=steps + 10, pct_start=0.05)
    st = 0; t0 = time.time()
    for ep in range(epochs):
        idx = np.random.choice(len(items), per_epoch, replace=False)
        for x, y in DataLoader(DS(idx), bs, shuffle=True, num_workers=15, drop_last=True, prefetch_factor=4):
            x = x.cuda(non_blocking=True); y = y.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e = m.emb(x)
            cos = e.float() @ torch.nn.functional.normalize(m.W, dim=1).T
            logits = 30 * (cos - 0.25 * torch.nn.functional.one_hot(y, ncls))
            loss = torch.nn.functional.cross_entropy(logits, y)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); st += 1
            if st % 500 == 0:
                acc = (cos.argmax(1) == y).float().mean().item()
                print(ep, st, steps, round(float(loss), 3), round(acc, 3), round(time.time() - t0), flush=True)
        torch.save({k: v for k, v in m.state_dict().items() if k != "W"}, "/data/place3.pt"); vol.commit()
    return st


@app.cls(image=img, volumes={"/data": vol}, gpu="L4", timeout=3600, max_containers=8, cpu=8)
class Emb:
    @modal.enter()
    def load(self):
        import torch
        M = build(); self.m = M(1); sd = torch.load("/data/place3.pt"); self.m.load_state_dict(sd, strict=False)
        self.m = self.m.cuda().half().eval()

    @modal.method()
    def run(self, split: str, name: str):
        import os, pickle, numpy as np, torch
        from concurrent.futures import ThreadPoolExecutor
        outp = f"/data/emb5/{split}/{name[:-4]}.npz"
        if os.path.exists(outp): return 0
        d = pickle.load(open(f"/data/frames/{split}/{name}", "rb"))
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


@app.function(image=img, volumes={"/data": vol}, timeout=6 * 3600)
def embed_all():
    e = Emb(); out = {}
    for split in ["validation", "train"]:
        names = sorted(x.path.split("/")[-1] for x in vol.listdir(f"frames/{split}") if x.path.endswith(".pkl"))
        out[split] = sum(e.run.starmap([(split, n) for n in names]))
        print(split, out[split], flush=True)
    return out


@app.local_entrypoint()
def emb_only():
    print("spawned", modal.Function.from_name("f1place3", "embed_all").spawn().object_id)


@app.local_entrypoint()
def main(epochs: int = 1, per_epoch: int = 600000):
    import sys, json
    sys.path.insert(0, ".."); import os; os.chdir("..")
    from metric import TR, pd, unicodedata
    t = pd.read_csv("train.csv"); t["track"] = t.track.map(lambda s: unicodedata.normalize("NFC", s))
    off, o = {}, 0
    for k in sorted(TR):
        off[k] = (o, TR[k][2]); o += int(TR[k][2] / BIN) + 1
    labels = {c: off[k] for c, k in zip(t.clip_id, t.track)}
    json.dump({k: v for k, v in off.items()}, open("place_bins.json", "w"))
    ho = []  # all train clips: this model serves validation only
    print("classes", o)
    print(train.remote(ho, labels, o, epochs, per_epoch))
    e = Emb()
    for split in ["validation", "train"]:
        names = sorted(x.path.split("/")[-1] for x in vol.listdir(f"frames/{split}") if x.path.endswith(".pkl"))
        print(split, sum(e.run.starmap([(split, n) for n in names])))
