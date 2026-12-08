import modal

app = modal.App("f1vo")
vol = modal.Volume.from_name("f1data")
img = (modal.Image.debian_slim(python_version="3.11")
       .pip_install("numpy", "pillow", "torch", "torchvision", "timm", "pandas"))
W, H = 320, 180


class Frames:
    """all jpegs in one numpy buffer (fork-safe, no refcount churn)"""
    def __init__(s, split):
        import pickle, glob, numpy as np
        bufs, offs, s.idx = [], [0], {}
        for f in sorted(glob.glob(f"/data/frames/{split}/*.pkl")):
            if f.endswith("99999.pkl"): continue
            for c, fs in pickle.load(open(f, "rb")).items():
                s.idx[c] = (len(offs) - 1, len(fs))
                for b in fs: bufs.append(b); offs.append(offs[-1] + len(b))
        s.buf = np.frombuffer(b"".join(bufs), np.uint8); s.offs = np.array(offs, np.int64)
    def get(s, c, k):
        i = s.idx[c][0] + k
        return s.buf[s.offs[i]:s.offs[i + 1]].tobytes()
    def n(s, c): return s.idx[c][1]
    def items(s):
        for c in s.idx: yield c, [s.get(c, k) for k in range(s.n(c))]


def load_frames(split):
    return Frames(split)


def rel(a, b):
    """motion of frame b in frame a's coords: dx, dy, dtheta(rad)"""
    import numpy as np
    th = np.deg2rad(a[2]); c, s = np.cos(th), np.sin(th)
    dx, dy = b[0] - a[0], b[1] - a[1]
    dth = np.deg2rad(b[2] - a[2]); dth = (dth + np.pi) % (2 * np.pi) - np.pi
    return np.array([c * dx + s * dy, -s * dx + c * dy, dth], np.float32)


def net():
    import timm, torch
    m = timm.create_model("resnet34", pretrained=True, in_chans=6, num_classes=3)
    return m


def prep(b):
    import io, numpy as np
    from PIL import Image
    im = Image.open(io.BytesIO(b)).convert("RGB").resize((W, H), Image.BILINEAR)
    return np.asarray(im)


@app.function(image=img, volumes={"/data": vol}, gpu="A10G", cpu=16, memory=98304, timeout=6 * 3600)
def train(holdout: list, epochs: int = 3, sub: int = 2, init: str = "", lr: float = 1e-3, out: str = "vo_r34.pt"):
    import numpy as np, torch, random, time
    from torch.utils.data import Dataset, DataLoader
    tel = np.load("/data/tel10.npy", allow_pickle=True).item()
    fr = load_frames("train")
    ho = set(holdout)
    items = []
    for c in fr.idx:
        if c in ho: continue
        n = min(fr.n(c), len(tel[c]))
        items += [(c, k) for k in range(0, n - 1)]
    print("pairs", len(items), flush=True)
    sc = np.array([8.0, 0.5, 0.02], np.float32)
    mean = np.array([0.485, 0.456, 0.406] * 2, np.float32) * 255; std = np.array([0.229, 0.224, 0.225] * 2, np.float32) * 255

    class DS(Dataset):
        def __init__(s, it): s.it = it
        def __len__(s): return len(s.it)
        def __getitem__(s, i):
            c, k = s.it[i]
            a, b = prep(fr.get(c, k)), prep(fr.get(c, k + 1))
            x = np.concatenate([a, b], 2).astype(np.float32)
            y = rel(tel[c][k], tel[c][k + 1]) / sc
            if random.random() < 0.5:  # mirror: flip y and dtheta
                x = x[:, ::-1].copy(); y = y * np.array([1, -1, -1], np.float32)
            return ((x - mean) / std).transpose(2, 0, 1), y

    m = net()
    if init: m.load_state_dict(torch.load(f"/data/{init}"))
    m = m.cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-4)
    steps = epochs * (len(items) // sub) // 128
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps + 10, pct_start=0.05)
    scaler = torch.cuda.amp.GradScaler(); st = 0; t0 = time.time()
    for ep in range(epochs):
        random.shuffle(items)
        dl = DataLoader(DS(items[:len(items) // sub]), 128, num_workers=15, drop_last=True, persistent_workers=False, prefetch_factor=4)
        for x, y in dl:
            x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last); y = y.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = m(x)
            loss = torch.nn.functional.smooth_l1_loss(p.float(), y, beta=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); st += 1
            if st % 500 == 0: print(ep, st, steps, float(loss), round(time.time() - t0), flush=True)
        torch.save(m.state_dict(), f"/data/{out}"); vol.commit()
    return st


@app.function(image=img, volumes={"/data": vol}, gpu="A10G", cpu=16, memory=65536, timeout=4 * 3600, max_containers=10)
def infer(split: str, only: list = None, tag: str = "", wts: str = "vo_r34.pt"):
    import numpy as np, torch
    from concurrent.futures import ThreadPoolExecutor
    sc = np.array([8.0, 0.5, 0.02], np.float32)
    mean = np.array([0.485, 0.456, 0.406] * 2, np.float32) * 255; std = np.array([0.229, 0.224, 0.225] * 2, np.float32) * 255
    m = net(); m.load_state_dict(torch.load(f"/data/{wts}")); m = m.cuda().eval().to(memory_format=torch.channels_last)
    fr = load_frames(split)
    only = set(only) if only else None
    out = {}
    ex = ThreadPoolExecutor(16)
    for c, fs in fr.items():
        if only and c not in only: continue
        ims = list(ex.map(prep, fs))
        X = np.stack([np.concatenate([ims[k], ims[k + 1]], 2) for k in range(len(ims) - 1)]).astype(np.float32)
        X = ((X - mean) / std).transpose(0, 3, 1, 2)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            x = torch.from_numpy(X).cuda().to(memory_format=torch.channels_last)
            p = m(x).float()
            pf = m(torch.flip(x, dims=[3])).float() * torch.tensor([1, -1, -1.], device="cuda")
        out[c] = (((p + pf) / 2).cpu().numpy() * sc).astype(np.float32)
    np.save(f"/data/vo_{split}{tag}.npy", out, allow_pickle=True); vol.commit()
    return len(out)


@app.local_entrypoint()
def main(epochs: int = 3, sub: int = 2):
    import pandas as pd
    t = pd.read_csv("../train.csv")
    ho = list(t.clip_id.sample(1500, random_state=1))
    print(train.remote(ho, epochs, sub))
    a = infer.spawn("train", ho); b = infer.spawn("validation")
    print(a.get(), b.get())


@app.local_entrypoint()
def shards(n: int = 8):
    import pandas as pd
    ids = list(pd.read_csv("../sample_submission.csv").clip_id)
    jobs = [("validation", ids[i::n], f"_{i}") for i in range(n)]
    print(list(infer.starmap(jobs)))


@app.local_entrypoint()
def ft(epochs: int = 3, lr: float = 3e-4, n: int = 8):
    import pandas as pd
    t = pd.read_csv("../train.csv")
    ho = list(t.clip_id.sample(1500, random_state=1))
    print(train.remote(ho, epochs, 1, "vo_r34.pt", lr, "vo_r34b.pt"))
    ids = list(pd.read_csv("../sample_submission.csv").clip_id)
    jobs = [("validation", ids[i::n], f"_b{i}", "vo_r34b.pt") for i in range(n)] + [("train", ho, "_b", "vo_r34b.pt")]
    print(list(infer.starmap(jobs)))
