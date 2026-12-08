"""Seen-circuit sequence model v2: per-frame place classification with clip context. Input per frame (10 Hz): raw
DINOv2 top-crop embedding (emb2) + speed + time + cumulative distance; a 4-layer transformer over the clip; every
frame token classifies its own 10 m bin on the clip's circuit (CE over that circuit's bins only) + sub-bin offset.
Output per clip: per-frame position (m) and confidence, to be used as an extra candidate set in lfit.
Modes as learnseen.py ('sim': held-out = ho1 + same-lap sisters + car clusters 18/7/0; 'full': all train -> val)."""
import modal, json
app = modal.App("f1learnseen2")
vol = modal.Volume.from_name("f1data")
img = modal.Image.debian_slim(python_version="3.11").pip_install("numpy", "torch")
BIN = 10.0


def load_emb(split):
    import glob, numpy as np
    E = {}
    for f in sorted(glob.glob(f"/data/emb2/{split}/*.npz")):
        if f.endswith("99999.npz"): continue
        z = np.load(f); o = 0; e = z["emb"]
        for c, n in zip(z["ids"], z["counts"]): E[str(c)] = e[o:o + n]; o += n
    return E


@app.function(image=img, volumes={"/data": vol}, gpu="L4", cpu=8, memory=98304, timeout=4 * 3600)
def run(mode: str, excl: list, eval_clips: list, track_of: dict, L_of: dict, val_tracks: dict, epochs: int = 15):
    import numpy as np, torch, torch.nn as nn, random, time, os
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    tel = np.load("/data/tel10.npy", allow_pickle=True).item()
    E = load_emb("train"); circs = sorted(set(track_of.values())); ci = {k: i for i, k in enumerate(circs)}
    nb = {k: int(L_of[k] / BIN) + 1 for k in circs}
    ex = set(excl); tr = [c for c in E if c in tel and c in track_of and c not in ex]
    print(mode, "train clips", len(tr), flush=True)

    def feats(emb, speed):
        n = min(len(emb), len(speed)); x = emb[:n].astype(np.float32)
        x = np.concatenate([x[:, :768] / (np.linalg.norm(x[:, :768], axis=1, keepdims=True) + 1e-6), x[:, 768:] / (np.linalg.norm(x[:, 768:], axis=1, keepdims=True) + 1e-6)], 1)
        sp = speed[:n]; d = np.concatenate([[0], np.cumsum(0.05 * (sp[1:] + sp[:-1]))])
        return np.concatenate([x, np.stack([sp / 80, np.arange(n) / 150, d / 500], 1).astype(np.float32)], 1), d

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.inp = nn.Linear(1539, 256); s.cemb = nn.Embedding(len(circs), 256)
            s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(256, 8, 512, 0.1, batch_first=True), 4)
            s.heads = nn.ModuleDict({k: nn.Linear(256, nb[k] * 2) for k in circs})  # logits + offsets per bin
        def forward(s, x, mask, c):
            h = s.inp(x) + s.cemb(c)[:, None]
            return s.enc(h, src_key_padding_mask=~mask)
    net = Net().cuda(); opt = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=0.01)
    bycirc = {}
    for c in tr: bycirc.setdefault(track_of[c], []).append(c)
    nsteps = epochs * len(tr) // 16
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=nsteps + 10, pct_start=0.05)
    t0 = time.time()
    for st in range(nsteps):
        k = random.choice(circs if True else None)
        while k not in bycirc: k = random.choice(circs)
        cs = random.sample(bycirc[k], min(16, len(bycirc[k]))); L = L_of[k]
        items = []
        for c in cs:
            T = tel[c]; sp = T[:, 3] * np.random.uniform(0.97, 1.03) * np.exp(np.random.normal(0, 0.03, len(T)))
            x, _ = feats(E[c], sp); n = len(x); pos = T[:n, 4] * L; items.append((x, pos))
        mx = max(len(x) for x, _ in items)
        X = np.zeros((len(items), mx, 1539), np.float32); M = np.zeros((len(items), mx), bool); P = np.zeros((len(items), mx), np.float32)
        for i, (x, p) in enumerate(items): X[i, :len(x)] = x; M[i, :len(x)] = True; P[i, :len(p)] = p
        X, M, P = torch.from_numpy(X).cuda(), torch.from_numpy(M).cuda(), torch.from_numpy(P).cuda()
        h = net(X, M, torch.full((len(items),), ci[k], device="cuda"))
        o = net.heads[k](h[M]); lg, of = o[:, :nb[k]], o[:, nb[k]:]
        b = (P[M] / BIN).long().clamp(0, nb[k] - 1); frac = P[M] / BIN - b - 0.5
        loss = nn.functional.cross_entropy(lg, b) + 2 * (of.gather(1, b[:, None])[:, 0] - frac).abs().mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if st % 1000 == 0: print(st, nsteps, round(float(loss), 3), round(time.time() - t0), flush=True)
    net.eval(); out = {}
    if mode == "sim":
        AUD = np.load("/data/ls/aud_sim.npy", allow_pickle=True).item()
        src = {c: (E[c], np.interp(np.arange(len(E[c])), np.arange(len(AUD[c])), AUD[c]) if c in AUD else tel[c][:, 3]) for c in eval_clips if c in E}
        tk = track_of
    else:
        V = load_emb("validation"); AUD = np.load("/data/ls/aud_val.npy", allow_pickle=True).item()
        src = {c: (V[c], np.interp(np.arange(len(V[c])), np.arange(len(AUD[c])), AUD[c])) for c in eval_clips}; tk = val_tracks
    with torch.no_grad():
        for c, (e, sp) in src.items():
            k = tk[c]; x, d = feats(e, sp)
            h = net(torch.from_numpy(x[None]).cuda(), torch.ones(1, len(x), dtype=torch.bool).cuda(), torch.tensor([ci[k]]).cuda())[0]
            o = net.heads[k](h); pr = torch.softmax(o[:, :nb[k]], 1); of = o[:, nb[k]:]
            j = pr.argmax(1); conf = pr.max(1).values
            pos = (j.float() + 0.5 + of.gather(1, j[:, None])[:, 0]) * BIN
            out[c] = (pos.cpu().numpy().astype(np.float32), conf.cpu().numpy().astype(np.float32))
    os.makedirs("/data/ls", exist_ok=True); np.save(f"/data/ls/pf_{mode}.npy", out, allow_pickle=True); vol.commit()
    return len(out)


@app.local_entrypoint()
def main(mode: str = "sim", epochs: int = 15):
    import os, sys
    sys.path.insert(0, ".."); os.chdir("..")
    from metric import TR, pd, unicodedata
    from fuse import UNSEEN
    t = pd.read_csv("train.csv"); t["track"] = t.track.map(lambda s: unicodedata.normalize("NFC", s))
    track_of = dict(zip(t.clip_id, t.track)); L_of = {k: float(v[2]) for k, v in TR.items()}
    car = json.load(open("modal/car_clips.json")); lap = json.load(open("modal/excl_lap.json"))
    ho1 = list(t.clip_id.sample(1500, random_state=1))
    sub = pd.read_csv("sub_A14.csv"); seen = sub[~sub.track.isin(UNSEEN)]
    if mode == "sim":
        print(run.remote(mode, sorted(set(lap) | set(car)), sorted(set(ho1) | set(car)), track_of, L_of, {}, epochs))
    else:
        print(run.remote(mode, [], list(seen.clip_id), track_of, L_of, dict(zip(seen.clip_id, seen.track)), epochs))
