"""Circuit-held-out VO: same recipe as vo.py main (3 epochs, sub=2, ImageNet init) but the training set
excludes every clip of the held-out circuits (plus the 1500 sim holdout). Infers on the held-out circuits' clips."""
import modal
import vo

app = vo.app
HC = ['2025_british', '2025_hungarian', '2025_spanish', '2025_canadian']


@app.local_entrypoint()
def cho(epochs: int = 3, sub: int = 2):
    import pandas as pd
    t = pd.read_csv("../train.csv")
    ho1 = set(t.clip_id.sample(1500, random_state=1))
    hc = list(t[t.track.isin(HC)].clip_id)
    excl = sorted(ho1 | set(hc))
    print('exclude', len(excl), 'held-out circuit clips', len(hc), flush=True)
    print(vo.train.remote(excl, epochs, sub, "", 1e-3, "vo_r34_cho.pt"))
    n = 4
    jobs = [("train", hc[i::n], f"_cho{i}", "vo_r34_cho.pt") for i in range(n)]
    print(list(vo.infer.starmap(jobs)))


@app.local_entrypoint()
def lap(epochs: int = 3, sub: int = 2):
    """Session-honest seen sim: train without the 1500 holdout clips AND every clip cut from their laps."""
    import json, pandas as pd
    t = pd.read_csv("../train.csv")
    ho1 = sorted(set(t.clip_id.sample(1500, random_state=1)))
    excl = json.load(open("excl_lap.json"))
    print('exclude', len(excl), flush=True)
    print(vo.train.remote(excl, epochs, sub, "", 1e-3, "vo_r34_lap.pt"))
    n = 4
    print(list(vo.infer.starmap([("train", ho1[i::n], f"_lap{i}", "vo_r34_lap.pt") for i in range(n)])))
