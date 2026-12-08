"""Does a vertical crop shift / zoom (camera-height compensation) raise retrieval similarity for cars absent
from train? Embed val frames with place3 under several crop offsets and report the mean top-1 similarity to the
train DB (emb5) per offset, separately for the given clip groups."""
import modal
import placerec3 as P
app = P.app
img = P.img.add_local_python_source("placerec3")
vol = P.vol


@app.function(image=img, volumes={"/data": vol}, gpu="L4", cpu=8, memory=65536, timeout=3600)
def probe(groups: dict, offsets: list, files: list):
    import glob, pickle, io, numpy as np, torch
    from PIL import Image
    M = P.build(); m = M(1); m.load_state_dict(torch.load("/data/place3.pt"), strict=False); m = m.cuda().half().eval()
    E = []
    for f in sorted(glob.glob("/data/emb5/train/*.npz")):
        E.append(np.load(f)["emb"])
    DB = torch.from_numpy(np.concatenate(E)).cuda().half(); DB = torch.nn.functional.normalize(DB.float(), dim=1).half()
    want = {c: g for g, cs in groups.items() for c in cs}
    frames = {}
    for f in ["/data/frames/validation/" + x for x in files]:
        d = pickle.load(open(f, "rb"))
        for c, fs in d.items():
            if c in want: frames[c] = [fs[i] for i in range(0, len(fs), 10)]
    mean = np.array([0.485, 0.456, 0.406], np.float32); std = np.array([0.229, 0.224, 0.225], np.float32)

    def prep(b, top, scale):
        im = Image.open(io.BytesIO(b)).convert("RGB"); w, h = im.size
        hh = int(h * P.CROP * scale); t0 = int(max(0, min(h - hh, top * h)))
        im = im.crop((0, t0, w, t0 + hh)).resize((P.RW, P.RH), Image.BILINEAR)
        return ((np.asarray(im, np.float32) / 255 - mean) / std).transpose(2, 0, 1)
    out = {}
    for top, scale in offsets:
        res = {}
        for c, fs in frames.items():
            x = torch.from_numpy(np.stack([prep(b, top, scale) for b in fs])).cuda().half()
            with torch.no_grad():
                e = m.emb(x).half()
                s = (e @ DB.T).max(1).values.float().mean().item()
            res.setdefault(want[c], []).append(s)
        out[f"{top:.2f}/{scale:.2f}"] = {g: float(np.mean(v)) for g, v in res.items()}
        print(top, scale, out[f"{top:.2f}/{scale:.2f}"], flush=True)
    return out


@app.local_entrypoint()
def tta():
    import json
    J = json.load(open("tta_groups.json")); g = J["groups"]
    offs = [(0.0, 1.0), (0.03, 1.0), (0.06, 1.0), (0.0, 0.9), (0.0, 1.1), (0.03, 1.1), (0.06, 1.15), (0.0, 1.2)]
    print(probe.remote(g, offs, J["files"]))
