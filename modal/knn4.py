import modal

app = modal.App("f1knn4")
vol = modal.Volume.from_name("f1data")
img = modal.Image.debian_slim(python_version="3.11").pip_install("numpy", "torch")
K = 32


def load(split):
    import numpy as np, glob
    ids, counts, embs = [], [], []
    seen = set()
    for f in sorted(glob.glob(f"/data/emb4/{split}/*.npz")):
        if f.endswith("99999.npz"): continue
        z = np.load(f)
        for c in z["ids"]: assert c not in seen; seen.add(c)
        ids += list(z["ids"]); counts += list(z["counts"]); embs.append(z["emb"])
    return ids, np.array(counts), np.concatenate(embs)


@app.function(image=img, volumes={"/data": vol}, gpu="L4", timeout=3600, memory=65536)
def knn(holdout: list, tag: str = "v1"):
    import numpy as np, torch
    tid, tc, te = load("train"); vid, vc, ve = load("validation")

    def norm(e):
        out = torch.empty(e.shape, dtype=torch.half, device="cuda")
        F = torch.nn.functional
        for i in range(0, len(e), 65536):
            x = torch.from_numpy(e[i:i + 65536]).cuda().float()
            x = torch.cat([F.normalize(x[:, :768], dim=1), F.normalize(x[:, 768:], dim=1)], 1)
            out[i:i + 65536] = F.normalize(x, dim=1).half()
        return out
    T = norm(te); V = norm(ve)
    clip_of = np.repeat(np.arange(len(tid)), tc)
    ho = set(holdout); hmask = np.array([tid[c] in ho for c in clip_of])
    hm = torch.from_numpy(hmask).cuda()

    def run(Q, D, mask=None):
        I, S = [], []
        for i in range(0, len(Q), 1024):
            s = Q[i:i + 1024] @ D.T
            if mask is not None: s[:, mask] = -2
            v, ix = s.topk(K, dim=1)
            I.append(ix.int().cpu().numpy()); S.append(v.float().cpu().numpy())
        return np.concatenate(I), np.concatenate(S)
    vI, vS = run(V, T)
    qsel = np.where(hmask)[0]
    hI, hS = run(T[torch.from_numpy(qsel).cuda()], T, hm)
    np.savez(f"/data/knn4_{tag}.npz", tid=np.array(tid), tc=tc, vid=np.array(vid), vc=vc,
             vI=vI, vS=vS.astype(np.float16), hq=qsel, hI=hI, hS=hS.astype(np.float16))
    vol.commit()
    return len(vid), len(qsel)


@app.local_entrypoint()
def main(tag: str = "v1"):
    import pandas as pd
    t = pd.read_csv("../train.csv")
    ho = list(t.clip_id.sample(1500, random_state=1))
    print(knn.remote(ho, tag))


@app.function(image=img, volumes={"/data": vol}, gpu="L4", timeout=3600, memory=65536)
def knn_vv(tag: str = "vv"):
    import numpy as np, torch
    vid, vc, ve = load("validation")
    F = torch.nn.functional
    V = torch.empty(ve.shape, dtype=torch.half, device="cuda")
    for i in range(0, len(ve), 65536):
        x = torch.from_numpy(ve[i:i + 65536]).cuda().float()
        x = torch.cat([F.normalize(x[:, :768], dim=1), F.normalize(x[:, 768:], dim=1)], 1)
        V[i:i + 65536] = F.normalize(x, dim=1).half()
    cl = torch.from_numpy(np.repeat(np.arange(len(vid)), vc)).cuda()
    I, S = [], []
    for i in range(0, len(V), 1024):
        s = V[i:i + 1024] @ V.T
        s[cl[i:i + 1024, None] == cl[None, :]] = -2
        v, ix = s.topk(K, dim=1)
        I.append(ix.int().cpu().numpy()); S.append(v.float().cpu().numpy())
    np.savez(f"/data/knn4_{tag}.npz", vid=np.array(vid), vc=vc, I=np.concatenate(I), S=np.concatenate(S).astype(np.float16))
    vol.commit()
    return len(vid)


@app.local_entrypoint()
def vv():
    print(knn_vv.remote())


@app.function(image=img, volumes={"/data": vol}, gpu="L4", timeout=3600, memory=65536)
def knn_sim(holdout: list, hidden_clips: list, tag: str = "sim", maxsim: float = 1.0):
    import numpy as np, torch
    tid, tc, te = load("train")
    F = torch.nn.functional
    T = torch.empty(te.shape, dtype=torch.half, device="cuda")
    for i in range(0, len(te), 65536):
        x = torch.from_numpy(te[i:i + 65536]).cuda().float()
        x = torch.cat([F.normalize(x[:, :768], dim=1), F.normalize(x[:, 768:], dim=1)], 1)
        T[i:i + 65536] = F.normalize(x, dim=1).half()
    clip_of = np.repeat(np.arange(len(tid)), tc)
    ho = set(holdout); hid = set(hidden_clips)
    isho = np.array([tid[c] in ho for c in clip_of]); ishid = np.array([tid[c] in hid for c in clip_of])
    qsel = np.where(isho)[0]
    dbmask = torch.from_numpy(isho | ishid).cuda()
    Q = T[torch.from_numpy(qsel).cuda()]
    qcl = torch.from_numpy(clip_of[qsel]).cuda()
    I, S, I2, S2 = [], [], [], []
    for i in range(0, len(Q), 1024):
        s = Q[i:i + 1024] @ T.T
        s2 = s[:, torch.from_numpy(qsel).cuda()].clone()
        s[:, dbmask] = -2
        if maxsim < 1: s[s > maxsim] = -2
        v, ix = s.topk(K, dim=1); I.append(ix.int().cpu().numpy()); S.append(v.float().cpu().numpy())
        s2[qcl[i:i + 1024, None] == qcl[None, :]] = -2
        v, ix = s2.topk(K, dim=1); I2.append(ix.int().cpu().numpy()); S2.append(v.float().cpu().numpy())
    np.savez(f"/data/knn4_{tag}.npz", tid=np.array(tid), tc=tc, hq=qsel, hI=np.concatenate(I), hS=np.concatenate(S).astype(np.float16),
             vvI=np.concatenate(I2), vvS=np.concatenate(S2).astype(np.float16))
    vol.commit()
    return len(qsel)


@app.local_entrypoint()
def sim(tag: str = "sim", maxsim: float = 1.0):
    import pandas as pd, unicodedata
    t = pd.read_csv("../train.csv")
    ho = list(t.clip_id.sample(1500, random_state=1))
    hidden = ["2025_british", "2025_spanish", "2025_hungarian"]
    hc = list(t.clip_id[t.track.isin(hidden)])
    print(knn_sim.remote(ho, hc, tag, maxsim))
