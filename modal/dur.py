import modal
from extract import img as _img, cdn, get
img = _img.add_local_python_source("extract")

app = modal.App("f1dur")


def mvhd(b):
    import struct
    j = b.find(b"mvhd")
    if j < 0: return None
    v = b[j + 4]
    if v == 0:
        ts, du = struct.unpack(">II", b[j + 16:j + 24])
    else:
        ts, du = struct.unpack(">IQ", b[j + 24:j + 36])
    return du / ts


@app.function(image=img, timeout=3600, max_containers=40)
def durs(split: str, items: list):
    import requests
    s = requests.Session(); url = cdn(split); out = {}
    for cid, off, size in items:
        b, url = get(s, url, off, off + min(65536, size), split)
        d = mvhd(b)
        if d is None:
            b, url = get(s, url, off + size - min(1 << 20, size), off + size, split)
            d = mvhd(b)
        out[cid] = d
    return out


@app.local_entrypoint()
def main():
    import json
    res = {}
    for split in ["train", "validation"]:
        idx = json.load(open(f"../{split}_index.json"))
        ch = [(split, idx[i:i + 300]) for i in range(0, len(idx), 300)]
        for r in durs.starmap(ch):
            res.update(r)
    json.dump(res, open("../durations.json", "w"))
    print(len(res))
