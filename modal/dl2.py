import modal
app = modal.App("f1slam")
vol = modal.Volume.from_name("f1data", create_if_missing=True)
img = (modal.Image.debian_slim(python_version="3.11")
       .apt_install("ffmpeg")
       .pip_install("huggingface_hub[hf_transfer]", "numpy", "pandas", "pillow", "torch", "torchvision", "timm", "scikit-learn")
       .env({"HF_XET_HIGH_PERFORMANCE": "1"}))
@app.function(image=img, volumes={"/data": vol}, timeout=86400, cpu=8, memory=16384)
def dl(fn: str):
    from huggingface_hub import hf_hub_download
    import os
    p = hf_hub_download("pxndey/csgy6643-p5", fn, repo_type="dataset", local_dir="/data/raw")
    print(fn, os.path.getsize(p)/1e9, "GB"); vol.commit()
@app.local_entrypoint()
def main():
    list(dl.starmap([("validation.tar",),("train.tar",)]))
