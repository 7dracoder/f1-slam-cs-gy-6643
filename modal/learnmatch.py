"""Learned map matcher for unseen circuits. A clip (yaw + distance, resampled on a 2 m distance grid) and a circuit
map (centreline heading on the same grid) are encoded by small 1D CNNs; the start score at every map position is
the cross-correlation of the two feature maps (a learned matched filter). Trained with soft-target cross-entropy
over all start positions, on train telemetry with VO-like corruption (yaw scale/lag/noise, distance scale/noise),
with whole circuits held out. Output: log-prob curves over start position (2 m grid, MAPS arc coordinates).
  hold='cho' : train without the 4 CHO circuits, score CHO clips (real VO yaw + audio distance)
  hold='none': train on all circuits, score validation unseen-circuit clips"""
import modal
app = modal.App("f1learnmatch")
vol = modal.Volume.from_name("f1data")
img = modal.Image.debian_slim(python_version="3.11").pip_install("numpy", "torch")
HC = ['2025_british', '2025_hungarian', '2025_spanish', '2025_canadian']
G = 2.0


def clip_feats(yaw_steps, dist_steps):
    import numpy as np
    th = np.concatenate([[0], np.cumsum(yaw_steps)]); d = np.concatenate([[0], np.cumsum(dist_steps)])
    D = d[-1]; u = np.arange(0, max(D, 2 * G), G)
    tu = np.interp(u, d, th); k = np.gradient(tu) / G
    tk = np.interp(u, d, np.arange(len(d)) * 0.1); v = np.gradient(u) / np.maximum(np.gradient(tk), 1e-3)
    return np.stack([k * 50.0, v / 80.0]).astype(np.float32)


def map_feats(m):
    import numpy as np
    sg, th = m["sg"], m["th"]; s = np.arange(0, sg[-1], G); t = np.interp(s, sg, th)
    return (np.gradient(t) / G * 50.0)[None].astype(np.float32)


def make():
    import torch.nn as nn

    def enc(cin):
        return nn.Sequential(nn.Conv1d(cin, 48, 9, padding=4), nn.GELU(), nn.Conv1d(48, 48, 9, padding=8, dilation=2), nn.GELU(),
                             nn.Conv1d(48, 48, 9, padding=16, dilation=4), nn.GELU(), nn.Conv1d(48, 24, 1))

    class M(nn.Module):
        def __init__(s):
            super().__init__(); s.c = enc(2); s.m = enc(1)
            import torch; s.temp = nn.Parameter(torch.tensor(3.0))
        def scores(s, cf, mf):  # cf (2,Lc) mf (1,N) -> (N-Lc+1,)
            import torch.nn.functional as F
            f = s.c(cf[None]); g = s.m(mf[None])
            return F.conv1d(g, f)[0, 0] * s.temp / (f.shape[-1] ** 0.5)
    return M()


@app.function(image=img, volumes={"/data": vol}, gpu="L4", cpu=8, memory=32768, timeout=3 * 3600)
def run(hold: str, steps: int = 6000, pr: float = 0.0, only_real: bool = False, seed: int = 0):
    import numpy as np, torch, random, time
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    maps = np.load("/data/lm/maps.npy", allow_pickle=True).item(); meta = np.load("/data/lm/train_meta.npy", allow_pickle=True).item()
    tel = np.load("/data/tel10.npy", allow_pickle=True).item()
    MF = {k: torch.from_numpy(map_feats(m)).cuda() for k, m in maps.items()}
    held = set(HC) if hold == "cho" else set()
    clips = [(c, k) for c, k in zip(meta["clip"], meta["track"]) if k not in held and c in tel]
    print("train clips", len(clips), flush=True)

    REAL = np.load("/data/lm/real_motion.npy", allow_pickle=True).item() if pr > 0 else {}
    REAL = {c: v for c, v in REAL.items() if c in tel}
    if only_real: clips = [x for x in clips if x[0] in REAL]; print("real-only clips", len(clips), flush=True)

    def sample(c, k):
        T = tel[c]; m = maps[k]
        if c in REAL and random.random() < pr:  # real VO yaw + audio distance for this clip
            v = REAL[c]; cf = clip_feats(v[:, 2], np.hypot(v[:, 0], v[:, 1]))
            return torch.from_numpy(cf).cuda(), np.interp(T[0, 4], m["fr"], m["sg"]) / G
        yaw = np.deg2rad(np.diff(T[:, 2])); yaw = (yaw + np.pi) % (2 * np.pi) - np.pi
        dist = np.hypot(np.diff(T[:, 0]), np.diff(T[:, 1]))
        # VO-like corruption of the yaw, audio-like corruption of the distance
        yaw = yaw * np.random.uniform(0.92, 1.08) + np.random.normal(0, 0.006, len(yaw))
        lag = np.random.randint(0, 3)
        if lag: yaw = np.concatenate([np.zeros(lag), yaw[:-lag]])
        yaw = yaw + np.random.normal(0, 0.002) * np.random.choice([0, 1])  # occasional drift
        dist = dist * np.random.uniform(0.96, 1.04) * np.exp(np.random.normal(0, 0.03, len(dist)))
        cf = clip_feats(yaw, dist)
        s0 = np.interp(T[0, 4], m["fr"], m["sg"]); j = s0 / G
        return torch.from_numpy(cf).cuda(), j
    net = make().cuda(); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps + 10, pct_start=0.05)
    t0 = time.time(); run_loss = 0
    for st in range(steps):
        loss = 0; nb = 0
        for c, k in random.sample(clips, 32):
            cf, j = sample(c, k); sc = net.scores(cf, MF[k]); n = sc.shape[0]
            if j >= n - 0.5: continue
            idx = torch.arange(n, device="cuda", dtype=torch.float32)
            tgt = torch.exp(-0.5 * ((idx - j) / 1.5) ** 2); tgt = tgt / tgt.sum()
            loss = loss - (tgt * torch.log_softmax(sc, 0)).sum(); nb += 1
        loss = loss / max(nb, 1); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        run_loss = 0.98 * run_loss + 0.02 * float(loss)
        if st % 500 == 0: print(st, round(run_loss, 3), round(time.time() - t0), flush=True)
    net.eval(); out = {}
    if hold == "cho":
        mo = np.load("/data/lm/cho_motion.npy", allow_pickle=True).item(); tk = dict(zip(meta["clip"], meta["track"]))
        items = [(c, tk[c], m) for c, m in mo.items()]
    else:
        mo = np.load("/data/lm/val_unseen_motion.npy", allow_pickle=True).item(); vm = np.load("/data/lm/val_unseen_meta.npy", allow_pickle=True).item()
        items = [(c, k, mo[c]) for c, k in zip(vm["clip"], vm["track"])]
    with torch.no_grad():
        for c, k, m in items:
            cf = torch.from_numpy(clip_feats(m[:, 2], np.hypot(m[:, 0], m[:, 1]))).cuda()
            out[c] = torch.log_softmax(net.scores(cf, MF[k]), 0).cpu().numpy().astype(np.float32)
    np.save(f"/data/lm/curves_{hold}_{steps}_{pr}_{int(only_real)}_s{seed}.npy", out, allow_pickle=True); vol.commit()
    return len(out)


@app.local_entrypoint()
def main(hold: str = "cho", steps: int = 6000, pr: float = 0.0, only_real: bool = False):
    print(run.remote(hold, steps, pr, only_real))


@app.local_entrypoint()
def grid(hold: str = "cho"):
    jobs = [(hold, s, 0.0, False, sd) for s in (400, 1000) for sd in (0,)] + [(hold, 600, 0.0, False, sd) for sd in (1, 2, 3)]
    print(list(run.starmap(jobs)))


@app.local_entrypoint()
def seeds(n: int = 8, steps: int = 600):
    jobs = [(h, steps, 0.0, False, sd) for h in ("cho", "none") for sd in range(10, 10 + n)]
    print(list(run.starmap(jobs)))


@app.local_entrypoint()
def mix(n: int = 4, steps: int = 600, pr: float = 0.3):
    jobs = [("cho", steps, pr, False, sd) for sd in range(20, 20 + n)]
    print(list(run.starmap(jobs)))
