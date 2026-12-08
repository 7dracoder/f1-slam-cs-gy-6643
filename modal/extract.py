import modal

app = modal.App("f1extract")
vol = modal.Volume.from_name("f1data", create_if_missing=True)
img = (modal.Image.debian_slim(python_version="3.11")
       .apt_install("ffmpeg")
       .pip_install("numpy", "requests"))

STEP = 5          # keep every 5th frame -> 10 fps
W, H = 384, 216   # stored frame size
CHUNK = 100
URL = "https://huggingface.co/datasets/pxndey/csgy6643-p5/resolve/main/{}.tar"


def cdn(split):
    import requests
    r = requests.head(URL.format(split), allow_redirects=False, timeout=30)
    return r.headers["location"]


def get(s, url, a, b, split):
    import time
    for k in range(8):
        try:
            r = s.get(url, headers={"Range": f"bytes={a}-{b - 1}"}, timeout=120)
            if r.status_code == 206 and len(r.content) == b - a:
                return r.content, url
            if r.status_code in (403, 410):
                url = cdn(split)
        except Exception:
            pass
        time.sleep(2 * (k + 1))
    raise RuntimeError(f"range fail {a}")


class RangeFile:
    def __init__(self, split):
        import requests
        self.split = split; self.url = cdn(split); self.s = requests.Session(); self.pos = 0

    def seek(self, p, w=0):
        self.pos = p if w == 0 else self.pos + p
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        b, self.url = get(self.s, self.url, self.pos, self.pos + n, self.split)
        self.pos += n
        return b


@app.function(image=img, volumes={"/data": vol}, timeout=7200, cpu=1)
def index(split: str):
    import tarfile, json
    out = []
    tf = tarfile.open(fileobj=RangeFile(split), mode="r:")
    for m in tf:
        if m.isfile() and m.name.endswith(".mp4"):
            out.append((m.name.split("/")[-1][:-4], m.offset_data, m.size))
        tf.members = []
        if len(out) % 1000 == 0: print(len(out), flush=True)
    json.dump(out, open(f"/data/{split}_index.json", "w"))
    vol.commit()
    return len(out)


@app.function(image=img, timeout=3600, cpu=1, memory=2048, max_containers=64)
def scan(split: str, a: int, b: int):
    import requests, tarfile
    url = cdn(split); out = []
    r = requests.get(url, headers={"Range": f"bytes={a}-{b + 1024 - 1}"}, stream=True, timeout=120)
    buf = b""; base = a
    for chunk in r.iter_content(1 << 22):
        buf += chunk
        i = 0
        while True:
            j = buf.find(b"ustar", i)
            if j < 0: break
            h = j - 257; i = j + 1
            if h < 0 or (base + h) % 512 or h + 512 > len(buf): continue
            try:
                ti = tarfile.TarInfo.frombuf(buf[h:h + 512], "utf-8", "surrogateescape")
            except Exception:
                continue
            if ti.isfile() and ti.name.endswith(".mp4") and base + h < b:
                out.append((ti.name.split("/")[-1][:-4], base + h + 512, ti.size))
        keep = len(buf) - (len(buf) % 512) - 512
        keep = max(keep, 0)
        base += keep; buf = buf[keep:]
    return out


@app.function(image=img, volumes={"/data": vol}, timeout=3600)
def fastindex(split: str):
    import requests, json
    total = int(requests.head(URL.format(split), allow_redirects=False, timeout=30).headers["x-linked-size"])
    seg = 1 << 31; jobs = [(split, a, min(a + seg, total)) for a in range(0, total, seg)]
    out = []
    for r in scan.starmap(jobs):
        out += r
    out = sorted(set(map(tuple, out)), key=lambda x: x[1])
    json.dump(out, open(f"/data/{split}_index.json", "w")); vol.commit()
    return len(out)


@app.function(image=img, volumes={"/data": vol}, timeout=3600, cpu=8, memory=8192, max_containers=50)
def extract(split: str, ci: int, items: list):
    import subprocess, os, pickle, requests
    outp = f"/data/frames/{split}/{ci:05d}.pkl"
    if os.path.exists(outp):
        return 0
    res = {}; s = requests.Session(); url = cdn(split)
    for cid, off, size in items:
        buf, url = get(s, url, off, off + size, split)
        p = f"/tmp/{cid}.mp4"; open(p, "wb").write(buf)
        cmd = ["ffmpeg", "-loglevel", "error", "-threads", "8", "-i", p,
               "-vf", f"select=not(mod(n\\,{STEP})),scale={W}:{H}:flags=area",
               "-vsync", "0", "-q:v", "3", "-f", "image2pipe", "-c:v", "mjpeg", "-"]
        data = subprocess.run(cmd, capture_output=True).stdout
        frames = []; i = 0
        while True:
            a = data.find(b"\xff\xd8", i)
            if a < 0: break
            e = data.find(b"\xff\xd9", a)
            if e < 0: break
            frames.append(data[a:e + 2]); i = e + 2
        res[cid] = frames
        os.remove(p)
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    pickle.dump(res, open(outp + ".tmp", "wb")); os.rename(outp + ".tmp", outp)
    vol.commit()
    return len(res)


@app.local_entrypoint()
def main(split: str = "validation", limit: int = 0):
    import json
    try:
        idx = json.loads(b"".join(vol.read_file(f"{split}_index.json")))
    except Exception:
        print("indexed", fastindex.remote(split))
        idx = json.loads(b"".join(vol.read_file(f"{split}_index.json")))
    if limit: idx = idx[:limit]
    chunks = [(split, i // CHUNK, idx[i:i + CHUNK]) for i in range(0, len(idx), CHUNK)]
    print(len(chunks), "chunks", flush=True)
    tot = 0
    for r in extract.starmap(chunks, return_exceptions=True):
        if isinstance(r, int): tot += r
        else: print("ERR", r, flush=True)
    print("done", tot)


@app.local_entrypoint()
def test(split: str = "validation"):
    r = scan.remote(split, 0, 50_000_000)
    print(len(r), r[:3])
    print(extract.remote(split, 99999, r[:2]))
