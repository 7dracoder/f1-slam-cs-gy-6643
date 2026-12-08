"""Clip-level sequence model for SEEN circuits. Input per frame (10 Hz): raw DINOv2 top-crop embedding (emb2,
untrained on our labels, so held-out evaluations are honest) + speed (telemetry with audio-like noise in
training; audio prediction at test) + time + cumulative distance. A small transformer encodes the clip; heads:
  start: classification over 10 m bins of the clip's circuit (shared bin-embedding table, cosine logits) + offset
  span:  log-span regression (residual over the speed integral)
Modes: 'sim' trains without the 1500 holdout + their same-lap sisters + car clusters 18/7/0 and predicts those
held-out sets; 'full' trains on everything and predicts validation seen clips.
Output /data/ls/pred_{mode}.npy: clip -> (start_m, span_m, start_logits_top) ."""
import modal, json
app = modal.App("f1learnseen")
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
def run(mode: str, excl: list, eval_clips: list, track_of: dict, L_of: dict, val_tracks: dict, epochs: int = 12):
    import numpy as np, torch, torch.nn as nn, random, time
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    tel = np.load("/data/tel10.npy", allow_pickle=True).item()
    E = load_emb("train"); circs = sorted(set(track_of.values())); ci = {k: i for i, k in enumerate(circs)}
    nb = {k: int(L_of[k] / BIN) + 1 for k in circs}; off = {}; o = 0
    for k in circs: off[k] = o; o += nb[k]
    ex = set(excl); tr = [c for c in E if c in tel and c in track_of and c not in ex]
    print(mode, "train clips", len(tr), "bins", o, flush=True)

    def feats(c, emb, speed):
        n = min(len(emb), len(speed)); x = emb[:n].astype(np.float32)
        x = np.concatenate([x[:, :768] / (np.linalg.norm(x[:, :768], axis=1, keepdims=True) + 1e-6), x[:, 768:] / (np.linalg.norm(x[:, 768:], axis=1, keepdims=True) + 1e-6)], 1)
        sp = speed[:n]; d = np.concatenate([[0], np.cumsum(0.05 * (sp[1:] + sp[:-1]))])
        aux = np.stack([sp / 80, np.arange(n) / 150, d / 500], 1).astype(np.float32)
        return np.concatenate([x, aux], 1), d

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.inp = nn.Linear(1539, 256); s.cemb = nn.Embedding(len(circs), 256)
            s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(256, 8, 512, 0.1, batch_first=True), 4)
            s.bins = nn.Parameter(torch.randn(o, 256) * 0.02); s.offh = nn.Linear(256, 1); s.spanh = nn.Linear(256, 1); s.scale = nn.Parameter(torch.tensor(20.0))
        def forward(s, x, mask, c):
            h = s.inp(x) + s.cemb(c)[:, None]
            h = s.enc(h, src_key_padding_mask=~mask)
            h0 = h[:, 0]  # first frame token carries the start
            hm = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
            z = nn.functional.normalize(h0 + hm, dim=1)
            return z, s.offh(h0)[:, 0], s.spanh(hm)[:, 0]
    net = Net().cuda(); opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.01)
    steps = epochs * len(tr) // 32; sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps + 10, pct_start=0.05)

    def batch(cs, train=True):
        X, M, C, Y, OF, SP, SB = [], [], [], [], [], [], []
        mx = 0; items = []
        for c in cs:
            T = tel[c]; k = track_of[c]; sp = T[:, 3] * (np.random.uniform(0.97, 1.03) * np.exp(np.random.normal(0, 0.03, len(T))) if train else 1)
            x, d = feats(c, E[c], sp); items.append((x, d, c, k)); mx = max(mx, len(x))
        for x, d, c, k in items:
            T = tel[c]; L = L_of[k]; s0 = T[0, 4] * L; span = (T[min(len(x), len(T)) - 1, 4] - T[0, 4]) * L
            pad = np.zeros((mx, x.shape[1]), np.float32); pad[:len(x)] = x; X.append(pad)
            m = np.zeros(mx, bool); m[:len(x)] = True; M.append(m); C.append(ci[k])
            b = int(s0 / BIN); Y.append(off[k] + b); OF.append(s0 / BIN - b - 0.5); SP.append(np.log(max(span, 1) / max(d[-1], 1))); SB.append(k)
        t = lambda a, dt=torch.float32: torch.tensor(np.array(a), dtype=dt).cuda()
        return t(X), t(M, torch.bool), t(C, torch.long), t(Y, torch.long), t(OF), t(SP), SB

    def logits(z, ks):
        W = nn.functional.normalize(net.bins, dim=1); lg = net.scale * z @ W.T
        mask = torch.full_like(lg, -1e4)
        for i, k in enumerate(ks): mask[i, off[k]:off[k] + nb[k]] = 0
        return lg + mask
    t0 = time.time(); st = 0
    for ep in range(epochs):
        random.shuffle(tr); net.train(); tot = 0
        for b in range(0, len(tr) - 31, 32):
            X, M, C, Y, OF, SP, ks = batch(tr[b:b + 32])
            z, of, spn = net(X, M, C); lg = logits(z, ks)
            loss = nn.functional.cross_entropy(lg, Y, label_smoothing=0.05) + 2 * (of - OF).abs().mean() + 5 * (spn - SP).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); st += 1; tot += float(loss)
        print("ep", ep, "loss %.3f" % (tot / max(1, len(tr) // 32)), round(time.time() - t0), flush=True)
    net.eval(); out = {}
    if mode == "sim":
        src = {c: (E[c], tel[c][:, 3]) for c in eval_clips if c in E}
        AUD = np.load("/data/ls/aud_sim.npy", allow_pickle=True).item()
        src = {c: (e, np.interp(np.arange(len(e)), np.arange(len(AUD[c])), AUD[c]) if c in AUD else s) for c, (e, s) in src.items()}
        tk = track_of
    else:
        V = load_emb("validation"); AUD = np.load("/data/ls/aud_val.npy", allow_pickle=True).item()
        src = {c: (V[c], np.interp(np.arange(len(V[c])), np.arange(len(AUD[c])), AUD[c])) for c in eval_clips}
        tk = val_tracks
    with torch.no_grad():
        for c, (e, sp) in src.items():
            k = tk[c]; x, d = feats(c, e, sp)
            X = torch.from_numpy(x[None]).cuda(); M = torch.ones(1, len(x), dtype=torch.bool).cuda(); C = torch.tensor([ci[k]]).cuda()
            z, of, spn = net(X, M, C); lg = logits(z, [k])[0, off[k]:off[k] + nb[k]]
            pr = torch.softmax(lg, 0); j = int(pr.argmax())
            # sub-bin: probability-weighted mean of the bins around the mode plus the offset head
            w = pr[max(0, j - 2):j + 3]; jj = torch.arange(max(0, j - 2), max(0, j - 2) + len(w), device="cuda").float()
            s0 = float(((w * jj).sum() / w.sum() + 0.5 + of[0]) * BIN)
            out[c] = (s0, float(np.exp(float(spn[0])) * d[-1]), float(pr.max()))
    import os; os.makedirs("/data/ls", exist_ok=True)
    np.save(f"/data/ls/pred_{mode}.npy", out, allow_pickle=True); vol.commit()
    return len(out)


@app.local_entrypoint()
def main(mode: str = "sim", epochs: int = 12):
    import os, sys
    sys.path.insert(0, ".."); os.chdir("..")
    from metric import TR, pd, unicodedata
    from fuse import UNSEEN
    t = pd.read_csv("train.csv"); t["track"] = t.track.map(lambda s: unicodedata.normalize("NFC", s))
    track_of = dict(zip(t.clip_id, t.track)); L_of = {k: float(v[2]) for k, v in TR.items()}
    car = json.load(open("modal/car_clips.json")); lap = json.load(open("modal/excl_lap.json"))
    ho1 = list(t.clip_id.sample(1500, random_state=1))
    sub = pd.read_csv("sub_A14.csv"); seen = sub[~sub.track.isin(UNSEEN)]
    val_tracks = dict(zip(seen.clip_id, seen.track))
    if mode == "sim":
        print(run.remote(mode, sorted(set(lap) | set(car)), sorted(set(ho1) | set(car)), track_of, L_of, {}, epochs))
    else:
        print(run.remote(mode, [], list(seen.clip_id), track_of, L_of, val_tracks, epochs))
