"""Speed from engine audio: dilated 1D CNN over the 50 Hz band-energy sequence -> speed at 10 Hz.
train(excl): fit on train clips not in excl, return / save predictions for `pred_clips` (train) and optionally validation.
Output dict clip -> speed (m/s) per 0.1 s, saved to /data/<out>."""
import modal

app = modal.App("f1audspeed")
vol = modal.Volume.from_name("f1data")
img = modal.Image.debian_slim(python_version="3.11").pip_install("numpy", "torch")


ADIR = "audio"


def load(split, adir=None):
    import glob, numpy as np
    S = {}
    for f in sorted(glob.glob(f"/data/{adir or ADIR}/{split}/*.npz")):
        z = np.load(f); o = 0
        for c, n in zip(z["ids"], z["counts"]):
            S[str(c)] = z["spec"][o:o + n]; o += n
    return S


def make_net(h=192, drop=0.0, nb=96):
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(s, nb=nb, h=h):
            super().__init__()
            L = [nn.Conv1d(nb, h, 5, padding=2), nn.GELU()]
            for d in (1, 2, 4, 8, 16, 32, 1, 4, 16):
                L += [nn.Conv1d(h, h, 3, padding=d, dilation=d), nn.GroupNorm(8, h), nn.GELU()]
                if drop: L.append(nn.Dropout(drop))
            s.body = nn.Sequential(*L); s.head = nn.Conv1d(h, 1, 1)

        def forward(s, x):  # x (B, nb, T50)
            y = s.head(s.body(x))[:, 0]  # (B, T50)
            return y
    return Net()


@app.function(image=img, volumes={"/data": vol}, gpu="A10G", cpu=8, memory=65536, timeout=4 * 3600)
def train(excl: list, pred_clips: list, out: str, epochs: int = 25, do_val: bool = False, seed: int = 0,
          h: int = 192, drop: float = 0.0, wd: float = 1e-4, tmask: int = 0, adir: str = "audio"):
    import numpy as np, torch, random, time
    global ADIR
    ADIR = adir
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    tel = np.load("/data/tel10.npy", allow_pickle=True).item()
    A = load("train"); ex = set(excl)
    ids = [c for c in A if c not in ex and c in tel]
    print("train clips", len(ids), flush=True)
    mu = np.concatenate([A[c][::20].astype(np.float32) for c in ids[:2000]]).mean(0)
    sd = np.concatenate([A[c][::20].astype(np.float32) for c in ids[:2000]]).std(0) + 1e-3
    net = make_net(h, drop, nb=next(iter(A.values())).shape[1]).cuda()
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=wd)
    CROP = 400  # 8 s at 50 Hz
    steps_per_ep = len(ids) // 32
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * steps_per_ep + 10, pct_start=0.1)

    def sample(c):
        S = A[c]; T = tel[c]; n10 = min(len(T), len(S) // 5)
        S = S[:n10 * 5]; v = T[:n10, 3]
        n = len(S)
        if n > CROP:
            a = random.randrange(0, (n - CROP) // 5 + 1) * 5
        else:
            a = 0
        s = S[a:a + CROP]; vv = v[a // 5:a // 5 + CROP // 5]
        x = np.zeros((CROP, S.shape[1]), np.float32); x[:len(s)] = (s.astype(np.float32) - mu) / sd
        y = np.zeros(CROP // 5, np.float32); m = np.zeros(CROP // 5, np.float32); y[:len(vv)] = vv; m[:len(vv)] = 1
        g = np.random.uniform(-0.3, 0.3)  # loudness jitter (log domain shift)
        x = x + g
        for _ in range(tmask):  # time masks (SpecAugment style); labels kept, the net must bridge gaps
            w_ = random.randint(5, 25); a_ = random.randint(0, CROP - w_); x[a_:a_ + w_] = 0
        return x, y, m
    t0 = time.time()
    for ep in range(epochs):
        random.shuffle(ids); net.train(); tot = 0
        for b in range(steps_per_ep):
            xs, ys, ms = zip(*[sample(c) for c in ids[b * 32:(b + 1) * 32]])
            x = torch.from_numpy(np.stack(xs)).cuda().transpose(1, 2); y = torch.from_numpy(np.stack(ys)).cuda(); m = torch.from_numpy(np.stack(ms)).cuda()
            p = net(x).view(len(xs), -1, 5).mean(2)
            loss = ((p - y).abs() * m).sum() / m.sum()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += float(loss)
        print(ep, "L1 m/s %.3f" % (tot / steps_per_ep), round(time.time() - t0), flush=True)
    net.eval()

    def predict(S):
        x = torch.from_numpy((S.astype(np.float32) - mu) / sd).cuda().T[None]
        with torch.no_grad():
            p = net(x)[0]
        n10 = len(S) // 5
        return p[:n10 * 5].view(n10, 5).mean(1).cpu().numpy()
    res = {c: predict(A[c]) for c in pred_clips if c in A}
    np.save(f"/data/{out}", res, allow_pickle=True)
    if do_val:
        V = load("validation")
        np.save(f"/data/{out.replace('.npy', '_val.npy')}", {c: predict(s) for c, s in V.items()}, allow_pickle=True)
    torch.save({"net": net.state_dict(), "mu": mu, "sd": sd}, f"/data/{out.replace('.npy', '.pt')}")
    vol.commit()
    return len(res)


HC = ['2025_british', '2025_hungarian', '2025_spanish', '2025_canadian']


@app.local_entrypoint()
def cho(epochs: int = 25):
    import pandas as pd
    t = pd.read_csv("../train.csv")
    ho1 = set(t.clip_id.sample(1500, random_state=1)); hc = list(t[t.track.isin(HC)].clip_id)
    print(train.remote(sorted(ho1 | set(hc)), hc + sorted(ho1), "aud_cho.npy", epochs))


@app.local_entrypoint()
def full(epochs: int = 25):
    import pandas as pd
    t = pd.read_csv("../train.csv")
    ho1 = sorted(set(t.clip_id.sample(1500, random_state=1)))
    print(train.remote(ho1, ho1, "aud_full.npy", epochs, True))


@app.local_entrypoint()
def ens(epochs: int = 80, seeds: str = "0,1,2", which: str = "cho"):
    """seed ensemble; which=cho (held-out circuits excluded) or full (only the 1500 sim holdout excluded, + val)."""
    import pandas as pd
    t = pd.read_csv("../train.csv")
    ho1 = set(t.clip_id.sample(1500, random_state=1)); hc = list(t[t.track.isin(HC)].clip_id)
    jobs = []
    for s in [int(x) for x in seeds.split(",")]:
        if which == "cho":
            jobs.append((sorted(ho1 | set(hc)), hc + sorted(ho1), f"aud_cho_e{epochs}_s{s}.npy", epochs, False, s))
        else:
            jobs.append((sorted(ho1), sorted(ho1), f"aud_full_e{epochs}_s{s}.npy", epochs, True, s))
    print(list(train.starmap(jobs)))


@app.local_entrypoint()
def lap(epochs: int = 80, seeds: str = "0,1,2"):
    """Session-honest seen sim: exclude the holdout clips and all clips from their laps."""
    import json, pandas as pd
    t = pd.read_csv("../train.csv")
    ho1 = sorted(set(t.clip_id.sample(1500, random_state=1)))
    excl = json.load(open("excl_lap.json"))
    jobs = [(excl, ho1, f"aud_lap_s{s}.npy", epochs, False, int(s)) for s in seeds.split(",")]
    print(list(train.starmap(jobs)))


@app.local_entrypoint()
def grid(epochs: int = 80):
    """CHO variants (held-out circuits excluded) to pick audio regularisation."""
    import pandas as pd
    t = pd.read_csv("../train.csv")
    ho1 = set(t.clip_id.sample(1500, random_state=1)); hc = list(t[t.track.isin(HC)].clip_id)
    ex = sorted(ho1 | set(hc)); pc = hc
    V = [dict(tag="d1", drop=0.1), dict(tag="tm", tmask=3), dict(tag="h3", h=320, drop=0.1), dict(tag="d1tm", drop=0.1, tmask=3, wd=1e-3)]
    jobs = [(ex, pc, f"aud_g_{v['tag']}.npy", epochs, False, 0, v.get('h', 192), v.get('drop', 0.0), v.get('wd', 1e-4), v.get('tmask', 0)) for v in V]
    print(list(train.starmap(jobs)))


@app.local_entrypoint()
def a2(epochs: int = 80, which: str = "cho", seeds: str = "0"):
    """finer spectra (audio2: 192 bands, 4096 window) with time masks; which = cho | lap | full."""
    import json, pandas as pd
    t = pd.read_csv("../train.csv")
    ho1 = sorted(set(t.clip_id.sample(1500, random_state=1))); hc = list(t[t.track.isin(HC)].clip_id)
    jobs = []
    for s in [int(x) for x in seeds.split(",")]:
        if which == "cho": ex, pc, dv = sorted(set(ho1) | set(hc)), hc, False
        elif which == "lap": ex, pc, dv = json.load(open("excl_lap.json")), ho1, False
        else: ex, pc, dv = ho1, ho1, True
        jobs.append((ex, pc, f"aud2_{which}_s{s}.npy", epochs, dv, s, 192, 0.0, 1e-4, 3, "audio2"))
    print(list(train.starmap(jobs)))


@app.local_entrypoint()
def allv(epochs: int = 80, seeds: str = "0,1,2"):
    """validation-only models: trained on every train clip, time masks on (best CHO variant)."""
    jobs = [([], [], f"aud_all_tm_s{s}.npy", epochs, True, int(s), 192, 0.0, 1e-4, 3, "audio") for s in seeds.split(",")]
    print(list(train.starmap(jobs)))
