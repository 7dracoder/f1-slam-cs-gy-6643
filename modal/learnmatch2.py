"""Learned map matcher v2: map side gets curvature AND the map-geometry speed prior (speedmap GBM, trained without
the evaluated circuits for hold='cho'); training picks the checkpoint with the best start accuracy on two held-in
train circuits used only for model selection (VAL). Same outputs as learnmatch.py."""
import modal
import learnmatch as LM
app = modal.App("f1learnmatch2")
img = LM.img.add_local_python_source("learnmatch")
vol = LM.vol
VAL = ['2025_belgian', '2025_japanese']


def map_feats2(m, vm):
    import numpy as np
    sg, th = m["sg"], m["th"]; s = np.arange(0, sg[-1], LM.G); t = np.interp(s, sg, th)
    v = np.interp(s, np.arange(len(vm)), vm)
    return np.stack([np.gradient(t) / LM.G * 50.0, v / 80.0]).astype(np.float32)


def make2():
    import torch, torch.nn as nn

    def enc(cin):
        return nn.Sequential(nn.Conv1d(cin, 48, 9, padding=4), nn.GELU(), nn.Conv1d(48, 48, 9, padding=8, dilation=2), nn.GELU(),
                             nn.Conv1d(48, 48, 9, padding=16, dilation=4), nn.GELU(), nn.Conv1d(48, 24, 1))

    class M(nn.Module):
        def __init__(s):
            super().__init__(); s.c = enc(2); s.m = enc(2); s.temp = nn.Parameter(torch.tensor(3.0))
        def scores(s, cf, mf):
            import torch.nn.functional as F
            f = s.c(cf[None]); g = s.m(mf[None]); return F.conv1d(g, f)[0, 0] * s.temp / (f.shape[-1] ** 0.5)
    return M()


@app.function(image=img, volumes={"/data": vol}, gpu="L4", cpu=8, memory=32768, timeout=3 * 3600)
def run(hold: str, steps: int = 3000, seed: int = 0, lr: float = 1e-3):
    import numpy as np, torch, random, time, copy
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    maps = np.load("/data/lm/maps.npy", allow_pickle=True).item(); meta = np.load("/data/lm/train_meta.npy", allow_pickle=True).item()
    tel = np.load("/data/tel10.npy", allow_pickle=True).item(); VM = np.load("/data/lm/vmap.npy", allow_pickle=True).item()["cho" if hold == "cho" else "all"]
    MF = {k: torch.from_numpy(map_feats2(m, VM[k])).cuda() for k, m in maps.items()}
    held = set(LM.HC) if hold == "cho" else set()
    clips = [(c, k) for c, k in zip(meta["clip"], meta["track"]) if k not in held and k not in VAL and c in tel]
    vclips = [(c, k) for c, k in zip(meta["clip"], meta["track"]) if k in VAL and c in tel][::3]

    def sample(c, k, rng):
        T = tel[c]; m = maps[k]
        yaw = np.deg2rad(np.diff(T[:, 2])); yaw = (yaw + np.pi) % (2 * np.pi) - np.pi
        dist = np.hypot(np.diff(T[:, 0]), np.diff(T[:, 1]))
        yaw = yaw * rng.uniform(0.92, 1.08) + rng.normal(0, 0.006, len(yaw))
        lag = rng.randint(0, 3)
        if lag: yaw = np.concatenate([np.zeros(lag), yaw[:-lag]])
        dist = dist * rng.uniform(0.96, 1.04) * np.exp(rng.normal(0, 0.03, len(dist)))
        return torch.from_numpy(LM.clip_feats(yaw, dist)).cuda(), np.interp(T[0, 4], m["fr"], m["sg"]) / LM.G
    vr = np.random.RandomState(123); VS = [sample(c, k, vr) + (k,) for c, k in vclips]
    net = make2().cuda(); opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps + 10, pct_start=0.05)
    rng = np.random.RandomState(seed); best = (-1, None, 0)

    def vscore():
        net.eval(); e = []
        with torch.no_grad():
            for cf, j, k in VS:
                sc = net.scores(cf, MF[k]); e.append(abs(int(sc.argmax()) - j) * LM.G)
        net.train(); e = np.array(e); return np.maximum(0, 1 - e / 100).mean()
    for st in range(steps):
        loss = 0; nb = 0
        for c, k in random.sample(clips, 32):
            cf, j = sample(c, k, rng); sc = net.scores(cf, MF[k]); n = sc.shape[0]
            if j >= n - 0.5: continue
            idx = torch.arange(n, device="cuda", dtype=torch.float32)
            tgt = torch.exp(-0.5 * ((idx - j) / 1.5) ** 2); tgt = tgt / tgt.sum()
            loss = loss - (tgt * torch.log_softmax(sc, 0)).sum(); nb += 1
        loss = loss / max(nb, 1); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if st % 100 == 99:
            v = vscore()
            if v > best[0]: best = (v, copy.deepcopy(net.state_dict()), st + 1)
            if st % 500 == 499: print(st + 1, 'val ss %.4f best %.4f @%d' % (v, best[0], best[2]), flush=True)
    net.load_state_dict(best[1]); net.eval(); out = {}
    if hold == "cho":
        mo = np.load("/data/lm/cho_motion.npy", allow_pickle=True).item(); tk = dict(zip(meta["clip"], meta["track"])); items = [(c, tk[c], m) for c, m in mo.items()]
    else:
        mo = np.load("/data/lm/val_unseen_motion.npy", allow_pickle=True).item(); vm = np.load("/data/lm/val_unseen_meta.npy", allow_pickle=True).item()
        items = [(c, k, mo[c]) for c, k in zip(vm["clip"], vm["track"])]
    with torch.no_grad():
        for c, k, m in items:
            cf = torch.from_numpy(LM.clip_feats(m[:, 2], np.hypot(m[:, 0], m[:, 1]))).cuda()
            out[c] = torch.log_softmax(net.scores(cf, MF[k]), 0).cpu().numpy().astype(np.float32)
    np.save(f"/data/lm/v2_{hold}_s{seed}.npy", out, allow_pickle=True); vol.commit()
    return best[0], best[2]


@app.local_entrypoint()
def main(n: int = 4, steps: int = 3000):
    jobs = [(h, steps, sd) for h in ("cho", "none") for sd in range(n)]
    print(list(run.starmap(jobs)))
