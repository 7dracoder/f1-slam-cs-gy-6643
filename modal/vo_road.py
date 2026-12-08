"""Circuit-generalising VO test: road-band crop (drops car body and most scenery), random frame gap 1-3
with a gap plane (forces a real motion measurement instead of a location->speed prior), photometric aug.
Trained without the 4 held-out circuits (+1500 sim holdout), inferred on held-out circuits (gap 1)."""
import modal
from vo import Frames, rel, img as _img, vol

img = _img.add_local_python_source("vo")
app = modal.App("f1voroad")
HC = ['2025_british', '2025_hungarian', '2025_spanish', '2025_canadian']
W, H = 384, 216
R0, R1 = 30, 134          # road band rows in the 384x216 frame
MEAN = [0.485, 0.456, 0.406]; STD = [0.229, 0.224, 0.225]
GAPS = (1, 2, 3)


def prep(b):
    import io, numpy as np
    from PIL import Image
    im = Image.open(io.BytesIO(b)).convert("RGB")
    if im.size != (W, H): im = im.resize((W, H), Image.BILINEAR)
    return np.asarray(im)[R0:R1]


def scale(g):
    import numpy as np
    return np.array([8.0 * g, 0.5 * g * g, 0.02 * g], np.float32)


def make_x(a, b, g, aug=None):
    import numpy as np
    x = np.concatenate([a, b], 2).astype(np.float32)
    if aug is not None: x = np.clip(x * aug[0] + aug[1], 0, 255)
    mean = np.array(MEAN * 2, np.float32) * 255; std = np.array(STD * 2, np.float32) * 255
    x = (x - mean) / std
    x = np.concatenate([x, np.full(x.shape[:2] + (1,), g / 3, np.float32)], 2)
    return x.transpose(2, 0, 1)


def net(pre=True):
    import timm
    return timm.create_model("resnet34", pretrained=pre, in_chans=7, num_classes=3)


@app.function(image=img, volumes={"/data": vol}, gpu="A10G", cpu=16, memory=98304, timeout=6 * 3600)
def train(excl: list, steps: int = 12000, lr: float = 1e-3, out: str = "vo_road.pt"):
    import numpy as np, torch, random, time
    from torch.utils.data import Dataset, DataLoader
    tel = np.load("/data/tel10.npy", allow_pickle=True).item()
    fr = Frames("train"); ex = set(excl); items = []
    for c in fr.idx:
        if c in ex: continue
        n = min(fr.n(c), len(tel[c]))
        items += [(c, k) for k in range(0, n - 3)]
    print("anchors", len(items), flush=True)

    class DS(Dataset):
        def __len__(s): return steps * 128
        def __getitem__(s, i):
            c, k = items[random.randrange(len(items))]; g = random.choice(GAPS)
            aug = (np.random.uniform(0.6, 1.4, 3).astype(np.float32), np.random.uniform(-30, 30, 3).astype(np.float32))
            aug = (np.concatenate([aug[0]] * 2), np.concatenate([aug[1]] * 2))
            x = make_x(prep(fr.get(c, k)), prep(fr.get(c, k + g)), g, aug)
            y = rel(tel[c][k], tel[c][k + g]) / scale(g)
            if random.random() < 0.5:
                x = x[:, :, ::-1].copy(); y = y * np.array([1, -1, -1], np.float32)
            return x, y

    m = net().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps + 10, pct_start=0.05)
    dl = DataLoader(DS(), 128, num_workers=15, prefetch_factor=4)
    st = 0; t0 = time.time()
    for x, y in dl:
        x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last); y = y.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = m(x)
        loss = torch.nn.functional.smooth_l1_loss(p.float(), y, beta=0.05)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step(); st += 1
        if st % 500 == 0: print(st, steps, float(loss), round(time.time() - t0), flush=True)
    torch.save(m.state_dict(), f"/data/{out}"); vol.commit()
    return st


@app.function(image=img, volumes={"/data": vol}, gpu="A10G", cpu=16, memory=65536, timeout=4 * 3600, max_containers=10)
def infer(split: str, only: list, tag: str, wts: str = "vo_road.pt"):
    import numpy as np, torch
    from concurrent.futures import ThreadPoolExecutor
    m = net(False); m.load_state_dict(torch.load(f"/data/{wts}")); m = m.cuda().eval().to(memory_format=torch.channels_last)
    fr = Frames(split); only = set(only) if only else None; out = {}; ex = ThreadPoolExecutor(16)
    flip = torch.tensor([1, -1, -1.], device="cuda")
    for c, fs in fr.items():
        if only is not None and c not in only: continue
        ims = list(ex.map(prep, fs))
        X = np.stack([make_x(ims[k], ims[k + 1], 1) for k in range(len(ims) - 1)])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            x = torch.from_numpy(X).cuda().to(memory_format=torch.channels_last)
            p = (m(x).float() + m(torch.flip(x, dims=[3])).float() * flip) / 2
        out[c] = (p.cpu().numpy() * scale(1)).astype(np.float32)
    np.save(f"/data/vo_{split}{tag}.npy", out, allow_pickle=True); vol.commit()
    return len(out)


@app.local_entrypoint()
def main(steps: int = 12000):
    import pandas as pd
    t = pd.read_csv("../train.csv")
    ho1 = set(t.clip_id.sample(1500, random_state=1)); hc = list(t[t.track.isin(HC)].clip_id)
    print(train.remote(sorted(ho1 | set(hc)), steps))
    n = 4
    print(list(infer.starmap([("train", hc[i::n], f"_road{i}") for i in range(n)])))
