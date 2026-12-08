"""Download a few raw train mp4s locally (byte ranges from the HF tar) to inspect frame timing."""
import json, sys, requests, pandas as pd
URL = "https://huggingface.co/datasets/pxndey/csgy6643-p5/resolve/main/train.tar"
idx = json.load(open('train_index.json'))
n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
out = sys.argv[2]
for cid, off, size in idx[:n]:
    r = requests.get(URL, headers={"Range": f"bytes={off}-{off + size - 1}"}, timeout=120)
    open(f"{out}/{cid}.mp4", "wb").write(r.content); print(cid, len(r.content), r.status_code)
