"""Multi-gap VO: one ResNet34 predicts motion for frame gaps of 1 and 5 steps (0.1 s, 0.5 s).
A 7th input plane carries the gap. Init from vo_r34b.pt. Photometric aug for domain shift."""
import modal
from vo import Frames, rel, prep, img as _img, vol

img = _img.add_local_python_source("vo")
app = modal.App("f1vo2")
GAPS = (1, 5)
SC = [0.0, 0.0]


def net(init=None):
    import timm, torch
    m = timm.create_model("resnet34", pretrained=False, in_chans=7, num_classes=3)
    if init:
        sd = torch.load(init)
        w = sd["conv1.weight"]; sd["conv1.weight"] = torch.cat([w, torch.zeros_like(w[:, :1])], 1)
        m.load_state_dict(sd)
    return m


def scale(g):
    import numpy as np
    return np.array([8.0 * g, 0.5 * g * g, 0.02 * g], np.float32)


MEAN = [0.485, 0.456, 0.406]; STD = [0.229, 0.224, 0.225]


def make_x(a, b, g, aug=None):
    import numpy as np
    x = np.concatenate([a, b], 2).astype(np.float32)
    if aug is not None: x = np.clip(x * aug[0] + aug[1], 0, 255)
    mean = np.array(MEAN * 2, np.float32) * 255; std = np.array(STD * 2, np.float32) * 255
    x = (x - mean) / std
    x = np.concatenate([x, np.full(x.shape[:2] + (1,), g / 5, np.float32)], 2)
    return x.transpose(2, 0, 1)


@app.function(image=img, volumes={"/data": vol}, gpu="A10G", cpu=16, memory=98304, timeout=8 * 3600)
def train(holdout: list, epochs: int = 3, lr: float = 4e-4, out: str = "vo2.pt"):
    import numpy as np, torch, random, time
    from torch.utils.data import Dataset, DataLoader
    tel = np.load("/data/tel10.npy", allow_pickle=True).item()
    fr = Frames("train"); ho = set(holdout); items = []
    for c in fr.idx:
        if c in ho: continue
        n = min(fr.n(c), len(tel[c]))
        for g in GAPS: items += [(c, k, g) for k in range(0, n - g)]
    print("pairs", len(items), flush=True)

    class DS(Dataset):
        def __init__(s, it): s.it = it
        def __len__(s): return len(s.it)
        def __getitem__(s, i):
            c, k, g = s.it[i]
            aug = (np.random.uniform(0.6, 1.4, 6).astype(np.float32), np.random.uniform(-30, 30, 6).astype(np.float32))
            aug = (np.concatenate([aug[0][:3]] * 2), np.concatenate([aug[1][:3]] * 2))  # same jitter on both frames
            x = make_x(prep(fr.get(c, k)), prep(fr.get(c, k + g)), g, aug)
            y = rel(tel[c][k], tel[c][k + g]) / scale(g)
            if random.random() < 0.5:
                x = x[:, :, ::-1].copy(); y = y * np.array([1, -1, -1], np.float32)
            return x, y

    m = net("/data/vo_r34b.pt").cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-4)
    steps = epochs * len(items) // 128
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps + 10, pct_start=0.03)
    st = 0; t0 = time.time()
    for ep in range(epochs):
        random.shuffle(items)
        dl = DataLoader(DS(items), 128, num_workers=15, drop_last=True, prefetch_factor=4)
        for x, y in dl:
            x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last); y = y.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = m(x)
            loss = torch.nn.functional.smooth_l1_loss(p.float(), y, beta=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); st += 1
            if st % 1000 == 0: print(ep, st, steps, float(loss), round(time.time() - t0), flush=True)
            if st % 5000 == 0: torch.save(m.state_dict(), f"/data/{out}"); vol.commit()
        torch.save(m.state_dict(), f"/data/{out}"); vol.commit()
    return st


@app.function(image=img, volumes={"/data": vol}, gpu="A10G", cpu=16, memory=65536, timeout=4 * 3600, max_containers=10)
def infer(split: str, only: list, tag: str, wts: str = "vo2.pt"):
    import numpy as np, torch
    from concurrent.futures import ThreadPoolExecutor
    m = net(); m.load_state_dict(torch.load(f"/data/{wts}")); m = m.cuda().eval().to(memory_format=torch.channels_last)
    fr = Frames(split); only = set(only); out = {}; ex = ThreadPoolExecutor(16)
    flip = torch.tensor([1, -1, -1.], device="cuda")
    for c, fs in fr.items():
        if c not in only: continue
        ims = list(ex.map(prep, fs)); res = []
        for g in GAPS:
            if len(ims) <= g: res.append(np.zeros((0, 3), np.float32)); continue
            X = np.stack([make_x(ims[k], ims[k + g], g) for k in range(len(ims) - g)])
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                x = torch.from_numpy(X).cuda().to(memory_format=torch.channels_last)
                p = (m(x).float() + m(torch.flip(x, dims=[3])).float() * flip) / 2
            res.append((p.cpu().numpy() * scale(g)).astype(np.float32))
        out[c] = res
    np.save(f"/data/vo2_{split}{tag}.npy", out, allow_pickle=True); vol.commit()
    return len(out)


@app.function(image=img, timeout=12 * 3600)
def pipeline(ho: list, ids: list, epochs: int, n: int = 8):
    print(train.remote(ho, epochs), flush=True)
    jobs = [("validation", ids[i::n], f"_{i}") for i in range(n)] + [("train", ho, "")]
    return list(infer.starmap(jobs))


@app.local_entrypoint()
def main(epochs: int = 3, n: int = 8):
    import pandas as pd
    t = pd.read_csv("../train.csv"); ho = list(t.clip_id.sample(1500, random_state=1))
    ids = list(pd.read_csv("../sample_submission.csv").clip_id)
    fc = modal.Function.from_name("f1vo2", "pipeline").spawn(ho, ids, epochs, n)
    print("spawned", fc.object_id)
