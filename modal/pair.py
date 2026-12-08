"""Cross-clip pair net: (query frame, neighbour frame from another lap) -> along-track offset in metres.
Label = (frac_q - frac_n) * L. Holdout clips are never used for training."""
import modal
from vo import Frames, prep, img as _img, vol

img = _img.add_local_python_source("vo")
app = modal.App("f1pair")
MEAN = [0.485, 0.456, 0.406]; STD = [0.229, 0.224, 0.225]
SC = 10.0


def net(init=None):
    import timm, torch
    m = timm.create_model("resnet34", pretrained=False, in_chans=6, num_classes=1)
    if init:
        sd = torch.load(init)
        sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
        print(m.load_state_dict(sd, strict=False))
    return m


def make_x(a, b, aug=None):
    import numpy as np
    x = np.concatenate([a, b], 2).astype(np.float32)
    if aug is not None: x = np.clip(x * aug[0] + aug[1], 0, 255)
    mean = np.array(MEAN * 2, np.float32) * 255; std = np.array(STD * 2, np.float32) * 255
    return ((x - mean) / std).transpose(2, 0, 1)


@app.function(image=img, volumes={"/data": vol}, gpu="A10G", cpu=16, memory=98304, timeout=8 * 3600)
def train(holdout: list, steps: int = 6000, bs: int = 128, lr: float = 4e-4, out: str = "pair.pt"):
    import numpy as np, torch, random, time
    from torch.utils.data import Dataset, DataLoader
    meta = np.load("/data/pairmeta.npy", allow_pickle=True).item()
    F, TRK, LL = meta["F"], meta["trk"], meta["L"]
    fr = Frames("train"); ho = set(holdout)
    clips = [c for c in fr.idx if c not in ho and c in F]
    per = {}
    for ci, c in enumerate(clips):
        n = min(fr.n(c), len(F[c]))
        per.setdefault(TRK[c], []).append((c, n))
    TA = {}
    for k, lst in per.items():
        cl, kk, ff = [], [], []
        for ci, (c, n) in enumerate(lst):
            cl.append(np.full(n, ci)); kk.append(np.arange(n)); ff.append(F[c][:n])
        cl, kk, ff = map(np.concatenate, (cl, kk, ff)); o = np.argsort(ff)
        TA[k] = (cl[o], kk[o], ff[o], [c for c, _ in lst])
    anchors = [(c, k) for c in clips for k in range(min(fr.n(c), len(F[c])))]
    print("anchors", len(anchors), flush=True)

    class DS(Dataset):
        def __len__(s): return steps * bs
        def __getitem__(s, i):
            rng = random
            for _ in range(20):
                c, k = anchors[rng.randrange(len(anchors))]
                tr = TRK[c]; cl, kk, ff, names = TA[tr]; L = LL[tr]
                f0 = F[c][k]
                u = rng.gauss(0, 6) if rng.random() < 0.5 else rng.uniform(-25, 25)
                j = int(np.searchsorted(ff, f0 + u / L))
                for jj in (j, j - 1, j + 1, j - 2, j + 2):
                    if 0 <= jj < len(ff) and names[cl[jj]] != c and abs(ff[jj] - f0) * L < 40:
                        c2, k2 = names[cl[jj]], int(kk[jj]); break
                else: continue
                y = (f0 - ff[jj]) * L / SC
                a, b = prep(fr.get(c, k)), prep(fr.get(c2, k2))
                aug = (np.random.uniform(0.6, 1.4, 3).astype(np.float32), np.random.uniform(-30, 30, 3).astype(np.float32))
                aug2 = (np.random.uniform(0.6, 1.4, 3).astype(np.float32), np.random.uniform(-30, 30, 3).astype(np.float32))
                x = np.concatenate([np.clip(a * aug[0] + aug[1], 0, 255), np.clip(b * aug2[0] + aug2[1], 0, 255)], 2)
                mean = np.array(MEAN * 2, np.float32) * 255; std = np.array(STD * 2, np.float32) * 255
                x = ((x - mean) / std).transpose(2, 0, 1)
                if rng.random() < 0.5: x = x[:, :, ::-1].copy()
                return x.astype(np.float32), np.array([y], np.float32)
            raise RuntimeError("no pair")

    m = net("/data/vo_r34b.pt").cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps + 10, pct_start=0.03)
    dl = DataLoader(DS(), bs, num_workers=15, prefetch_factor=4)
    st = 0; t0 = time.time(); run = 0
    for x, y in dl:
        x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last); y = y.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = m(x)
        loss = torch.nn.functional.smooth_l1_loss(p.float(), y, beta=0.05)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step(); st += 1
        mae = float((p.float() - y).abs().mean()) * SC
        run = 0.98 * run + 0.02 * mae if st > 1 else mae
        if st % 200 == 0: print(st, steps, round(float(loss), 4), "mae_m", round(run, 2), round(time.time() - t0), flush=True)
        if st % 1000 == 0: torch.save(m.state_dict(), f"/data/{out}"); vol.commit()
    torch.save(m.state_dict(), f"/data/{out}"); vol.commit()
    return st


@app.function(image=img, volumes={"/data": vol}, gpu="A10G", cpu=16, memory=65536, timeout=4 * 3600, max_containers=12)
def infer(job: str, part: int, nparts: int, wts: str = "pair.pt", tag: str = ""):
    """job npz on volume: qsplit(str), qclip(obj array of clip ids per row), qk, nclip (rows,K) obj, nk (rows,K)."""
    import numpy as np, torch
    from torch.utils.data import Dataset, DataLoader
    z = np.load(f"/data/{job}", allow_pickle=True)
    qsplit = str(z["qsplit"]); qclip, qk, nclip, nk = z["qclip"], z["qk"], z["nclip"], z["nk"]
    N, K = nk.shape
    rows = np.arange(N)[part::nparts]
    ftr = Frames("train"); fq = ftr if qsplit == "train" else Frames(qsplit)

    class DS(Dataset):
        def __len__(s): return len(rows) * K
        def __getitem__(s, i):
            r, j = rows[i // K], i % K
            a = prep(fq.get(qclip[r], int(qk[r]))); b = prep(ftr.get(nclip[r, j], int(nk[r, j])))
            return make_x(a, b)
    m = net(); m.load_state_dict(torch.load(f"/data/{wts}"))
    m = m.cuda().eval().to(memory_format=torch.channels_last)
    out = np.zeros((len(rows), K), np.float32); o = 0
    dl = DataLoader(DS(), 256, num_workers=15, prefetch_factor=4)
    for x in dl:
        x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            p = (m(x).float() + m(torch.flip(x, dims=[3])).float()) / 2
        v = p[:, 0].cpu().numpy() * SC
        out.reshape(-1)[o:o + len(v)] = v; o += len(v)
    np.save(f"/data/pairout_{job[:-4]}{tag}_{part}.npy", {"rows": rows, "d": out}, allow_pickle=True); vol.commit()
    return len(rows)


@app.local_entrypoint()
def main(steps: int = 6000):
    import pandas as pd
    t = pd.read_csv("../train.csv"); ho = list(t.clip_id.sample(1500, random_state=1))
    fc = modal.Function.from_name("f1pair", "train").spawn(ho, steps)
    print("spawned", fc.object_id)
