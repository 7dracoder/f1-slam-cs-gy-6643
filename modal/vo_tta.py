"""Test-time adaptation of VO: fine-tune vo_r34b on train labels + map-derived val pseudo-labels."""
import modal
import vo as V

img = V.img.add_local_python_source("vo")
app = modal.App("f1vott")
vol = V.vol


@app.function(image=img, volumes={"/data": vol}, gpu="A10G", cpu=16, memory=131072, timeout=6 * 3600)
def train(holdout: list, unseen_clips: list, n_train: int = 500000, epochs: int = 1, lr: float = 2e-4, init: str = "vo_r34b.pt", pfile: str = "pseudo_val.npy", out: str = "vo_tta.pt"):
    import numpy as np, torch, random, time
    from torch.utils.data import Dataset, DataLoader
    tel = np.load("/data/tel10.npy", allow_pickle=True).item()
    ps = np.load(f"/data/{pfile}", allow_pickle=True).item()
    ftr = V.Frames("train"); fva = V.Frames("validation"); ho = set(holdout); us = set(unseen_clips)
    tr_items = [(0, c, k) for c in ftr.idx if c not in ho for k in range(min(ftr.n(c), len(tel[c])) - 1)]
    va_items = []
    for c, y in ps.items():
        n = min(fva.n(c) - 1, len(y))
        va_items += [(1, c, k) for k in range(n)] * (3 if c in us else 1)
    print("train pairs", len(tr_items), "val pseudo pairs", len(va_items), flush=True)
    sc = np.array([8.0, 0.5, 0.02], np.float32)
    mean = np.array([0.485, 0.456, 0.406] * 2, np.float32) * 255; std = np.array([0.229, 0.224, 0.225] * 2, np.float32) * 255

    class DS(Dataset):
        def __init__(s, it): s.it = it
        def __len__(s): return len(s.it)
        def __getitem__(s, i):
            src, c, k = s.it[i]
            fr = ftr if src == 0 else fva
            x = np.concatenate([V.prep(fr.get(c, k)), V.prep(fr.get(c, k + 1))], 2).astype(np.float32)
            y = (V.rel(tel[c][k], tel[c][k + 1]) if src == 0 else ps[c][k]) / sc
            if random.random() < 0.5:
                x = x[:, ::-1].copy(); y = y * np.array([1, -1, -1], np.float32)
            return ((x - mean) / std).transpose(2, 0, 1), y.astype(np.float32)

    m = V.net(); m.load_state_dict(torch.load(f"/data/{init}")); m = m.cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-4)
    per = n_train + len(va_items); steps = epochs * per // 128
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps + 10, pct_start=0.05)
    st = 0; t0 = time.time()
    for ep in range(epochs):
        items = random.sample(tr_items, n_train) + va_items; random.shuffle(items)
        for x, y in DataLoader(DS(items), 128, num_workers=15, drop_last=True, prefetch_factor=4):
            x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last); y = y.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = m(x)
            loss = torch.nn.functional.smooth_l1_loss(p.float(), y, beta=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); st += 1
            if st % 1000 == 0: print(ep, st, steps, float(loss), round(time.time() - t0), flush=True)
    torch.save(m.state_dict(), f"/data/{out}"); vol.commit()
    return st


@app.function(image=img, timeout=10 * 3600)
def pipeline(ho: list, us: list, ids: list, n: int = 8, r: int = 1):
    kw = {} if r == 1 else dict(init="vo_tta.pt", pfile=f"pseudo_val{r}.npy", out=f"vo_tta{r}.pt")
    print(train.remote(ho, us, **kw), flush=True)
    w = "vo_tta.pt" if r == 1 else f"vo_tta{r}.pt"; tg = "_t" if r == 1 else f"_t{r}x"
    jobs = [("validation", ids[i::n], f"{tg}{i}", w) for i in range(n)] + [("train", ho, tg, w)]
    return list(infer.starmap(jobs))


@app.function(image=img, volumes={"/data": vol}, gpu="A10G", cpu=16, memory=65536, timeout=4 * 3600, max_containers=10)
def infer(split: str, only: list, tag: str, wts: str):
    import numpy as np, torch
    from concurrent.futures import ThreadPoolExecutor
    sc = np.array([8.0, 0.5, 0.02], np.float32)
    mean = np.array([0.485, 0.456, 0.406] * 2, np.float32) * 255; std = np.array([0.229, 0.224, 0.225] * 2, np.float32) * 255
    m = V.net(); m.load_state_dict(torch.load(f"/data/{wts}")); m = m.cuda().eval().to(memory_format=torch.channels_last)
    fr = V.Frames(split); only = set(only); out = {}; ex = ThreadPoolExecutor(16)
    for c, fs in fr.items():
        if c not in only: continue
        ims = list(ex.map(V.prep, fs))
        X = np.stack([np.concatenate([ims[k], ims[k + 1]], 2) for k in range(len(ims) - 1)]).astype(np.float32)
        X = ((X - mean) / std).transpose(0, 3, 1, 2)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            x = torch.from_numpy(X).cuda().to(memory_format=torch.channels_last)
            p = m(x).float(); pf = m(torch.flip(x, dims=[3])).float() * torch.tensor([1, -1, -1.], device="cuda")
        out[c] = (((p + pf) / 2).cpu().numpy() * sc).astype(np.float32)
    np.save(f"/data/vo_{split}{tag}.npy", out, allow_pickle=True); vol.commit()
    return len(out)


@app.local_entrypoint()
def main():
    import pandas as pd, sys
    sys.path.insert(0, "..")
    t = pd.read_csv("../train.csv"); ho = list(t.clip_id.sample(1500, random_state=1))
    R = pd.read_pickle("../val_t3.pkl"); us = list(R.clip_id[R.track.isin(["2025_dutch", "2025_miami", "2025_são_paulo"])])
    ids = list(pd.read_csv("../sample_submission.csv").clip_id)
    print("spawned", modal.Function.from_name("f1vott", "pipeline").spawn(ho, us, ids, 8, 2).object_id)
