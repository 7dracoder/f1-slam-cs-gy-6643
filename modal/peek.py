import modal

app = modal.App("f1peek")
vol = modal.Volume.from_name("f1data")
img = modal.Image.debian_slim(python_version="3.11").pip_install("numpy", "pillow")


@app.function(image=img, volumes={"/data": vol}, timeout=1800, cpu=4, memory=16384)
def montage(groups: list):
    """groups: list of (label, [clip ids]) -> jpeg bytes, one row per group"""
    import pickle, glob, io
    from PIL import Image, ImageDraw
    want = {c for _, cs in groups for c in cs}; got = {}
    for f in sorted(glob.glob("/data/frames/validation/*.pkl")):
        d = pickle.load(open(f, "rb"))
        for c in want & set(d):
            fs = d[c]; got[c] = fs[len(fs) // 2]
        if len(got) == len(want): break
    W, H = 384, 216; cols = max(len(cs) for _, cs in groups)
    M = Image.new("RGB", (W * cols, H * len(groups)))
    dr = ImageDraw.Draw(M)
    for r, (lab, cs) in enumerate(groups):
        for j, c in enumerate(cs):
            if c in got: M.paste(Image.open(io.BytesIO(got[c])), (j * W, r * H))
        dr.text((5, r * H + 5), lab, fill=(255, 255, 0))
    b = io.BytesIO(); M.save(b, "JPEG", quality=80); return b.getvalue()


@app.local_entrypoint()
def main(inp: str = "../peek_groups.json", out: str = "../peek.jpg"):
    import json
    open(out, "wb").write(montage.remote(json.load(open(inp))))
