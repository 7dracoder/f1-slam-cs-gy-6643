"""Self-training test on the car-held-out sim. Two place models from raw DINOv2 (same recipe as placerec.py):
  base:   trained on train clips WITHOUT the held-out cars (clusters 18/7/0)
  pseudo: same, plus the held-out cars' frames labelled with carsim round-1 pseudo fractions
Then embed train frames and run car-held-out kNN (queries = held-out cars, DB = the rest, plus query-query).
Output /data/knn_self_{mode}.npz in the knn_sim layout."""
import modal, json
import placerec as P
app = modal.App("f1self")
img = P.img.add_local_python_source("placerec")
vol = P.vol


@app.function(image=img, volumes={"/data": vol}, gpu="A10G", cpu=16, memory=65536, timeout=6 * 3600)
def train(mode: str, car: list, labels: dict, ncls: int, epochs: int = 2, per_epoch: int = 300000, bs: int = 64):
    import numpy as np, torch, time, pickle, glob
    from torch.utils.data import Dataset, DataLoader
    tel = np.load("/data/tel10.npy", allow_pickle=True).item(); car = set(car)
    pseudo = np.load("/data/pseudo_car.npy", allow_pickle=True).item() if mode == "pseudo" else {}
    bufs, offs, items = [], [0], []
    for f in sorted(glob.glob("/data/frames/train/*.pkl")):
        for c, fs in pickle.load(open(f, "rb")).items():
            if c not in labels: continue
            if c in car and c not in pseudo: continue
            o, L = labels[c]; fr = pseudo[c] if c in car else tel[c][:, 4]
            n = min(len(fs), len(fr))
            for k in range(0, n, 2):
                if not np.isfinite(fr[k]): continue
                bufs.append(fs[k]); offs.append(offs[-1] + len(fs[k]))
                items.append(o + int(np.clip(fr[k], 0, 1) * L / P.BIN))
    buf = np.frombuffer(b"".join(bufs), np.uint8); offs = np.array(offs); items = np.array(items); del bufs
    print(mode, "frames", len(items), flush=True)

    class DS(Dataset):
        def __init__(s, idx): s.idx = idx
        def __len__(s): return len(s.idx)
        def __getitem__(s, i):
            j = s.idx[i]
            return P.prep(buf[offs[j]:offs[j + 1]].tobytes(), True), items[j]
    M = P.build(); m = M(ncls).cuda()
    opt = torch.optim.AdamW([{"params": m.b.parameters(), "lr": 2e-5}, {"params": list(m.p.parameters()) + [m.W], "lr": 2e-3}], weight_decay=0.02)
    steps = epochs * per_epoch // bs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [2e-5, 2e-3], total_steps=steps + 10, pct_start=0.05)
    st = 0; t0 = time.time()
    for ep in range(epochs):
        idx = np.random.choice(len(items), per_epoch, replace=False)
        for x, y in DataLoader(DS(idx), bs, shuffle=True, num_workers=15, drop_last=True, prefetch_factor=4):
            x = x.cuda(non_blocking=True); y = y.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e = m.emb(x)
            cos = e.float() @ torch.nn.functional.normalize(m.W, dim=1).T
            loss = torch.nn.functional.cross_entropy(30 * (cos - 0.25 * torch.nn.functional.one_hot(y, ncls)), y)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); st += 1
            if st % 1000 == 0: print(mode, ep, st, steps, round(float(loss), 3), round(time.time() - t0), flush=True)
    torch.save({k: v for k, v in m.state_dict().items() if k != "W"}, f"/data/place_self_{mode}.pt"); vol.commit()
    return st


@app.cls(image=img, volumes={"/data": vol}, gpu="L4", timeout=3600, max_containers=8, cpu=8)
class Emb:
    mode: str = modal.parameter()

    @modal.enter()
    def load(self):
        import torch
        M = P.build(); self.m = M(1); self.m.load_state_dict(torch.load(f"/data/place_self_{self.mode}.pt"), strict=False)
        self.m = self.m.cuda().half().eval()

    @modal.method()
    def run(self, name: str):
        import os, pickle, numpy as np, torch
        from concurrent.futures import ThreadPoolExecutor
        outp = f"/data/emb_self_{self.mode}/train/{name[:-4]}.npz"
        if os.path.exists(outp): return 0
        d = pickle.load(open(f"/data/frames/train/{name}", "rb"))
        ids, counts, frames = [], [], []
        for k, v in d.items(): ids.append(k); counts.append(len(v)); frames += v
        with ThreadPoolExecutor(8) as ex: arr = list(ex.map(P.prep, frames))
        outs = []
        with torch.no_grad():
            for i in range(0, len(arr), 256):
                outs.append(self.m.emb(torch.from_numpy(np.stack(arr[i:i + 256])).cuda().half()).float().cpu().numpy().astype(np.float16))
        os.makedirs(os.path.dirname(outp), exist_ok=True)
        np.savez(outp, ids=np.array(ids), counts=np.array(counts), emb=np.concatenate(outs)); vol.commit()
        return len(ids)


@app.function(image=img, volumes={"/data": vol}, gpu="L4", timeout=3600, memory=65536)
def knn(mode: str, car: list):
    import numpy as np, torch, glob
    ids, counts, embs = [], [], []
    for f in sorted(glob.glob(f"/data/emb_self_{mode}/train/*.npz")):
        if f.endswith("99999.npz"): continue
        z = np.load(f); ids += list(z["ids"]); counts += list(z["counts"]); embs.append(z["emb"])
    tid, tc = np.array(ids), np.array(counts)
    T = torch.nn.functional.normalize(torch.from_numpy(np.concatenate(embs)).cuda().float(), dim=1).half()
    clip_of = np.repeat(np.arange(len(tid)), tc); cs = set(car)
    isq = np.array([tid[c] in cs for c in clip_of]); qsel = np.where(isq)[0]
    qs = torch.from_numpy(qsel).cuda(); Q = T[qs]; qcl = torch.from_numpy(clip_of[qsel]).cuda(); dbm = torch.from_numpy(isq).cuda()
    I, S, I2, S2 = [], [], [], []
    for i in range(0, len(Q), 1024):
        s = Q[i:i + 1024] @ T.T; s2 = s[:, qs].clone(); s[:, dbm] = -2
        v, ix = s.topk(32, dim=1); I.append(ix.int().cpu().numpy()); S.append(v.float().cpu().numpy())
        s2[qcl[i:i + 1024, None] == qcl[None, :]] = -2
        v, ix = s2.topk(32, dim=1); I2.append(ix.int().cpu().numpy()); S2.append(v.float().cpu().numpy())
    np.savez(f"/data/knn_self_{mode}.npz", tid=tid, tc=tc, hq=qsel, hI=np.concatenate(I), hS=np.concatenate(S).astype(np.float16),
             vvI=np.concatenate(I2), vvS=np.concatenate(S2).astype(np.float16))
    vol.commit(); return len(qsel)


@app.function(image=img, volumes={"/data": vol}, timeout=8 * 3600)
def pipeline(mode: str, car: list, labels: dict, ncls: int):
    print(train.remote(mode, car, labels, ncls), flush=True)
    names = sorted(e.path.split("/")[-1] for e in vol.listdir("/frames/train") if e.path.endswith(".pkl") and not e.path.endswith("99999.pkl"))
    print(sum(Emb(mode=mode).run.map(names)), flush=True)
    return knn.remote(mode, car)


@app.local_entrypoint()
def main():
    import os, sys
    sys.path.insert(0, ".."); os.chdir("..")
    from metric import TR, pd, unicodedata
    t = pd.read_csv("train.csv"); t["track"] = t.track.map(lambda s: unicodedata.normalize("NFC", s))
    off, o = {}, 0
    for k in sorted(TR):
        off[k] = (o, TR[k][2]); o += int(TR[k][2] / P.BIN) + 1
    labels = {c: off[k] for c, k in zip(t.clip_id, t.track)}
    car = json.load(open("modal/car_clips.json"))
    calls = [pipeline.spawn(m, car, labels, o) for m in ("base", "pseudo")]
    print([c.object_id for c in calls])
