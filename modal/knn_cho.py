"""Circuit-held-out kNN: queries = every clip of the held-out circuits, DB = train without them,
plus query-query (vv) neighbours. Run with EMB=1 (knn.py, emb) or EMB=2 (knn2.py, emb2)."""
import os, importlib
mod = importlib.import_module('knn' if os.environ.get('EMB', '1') == '1' else 'knn2')
app = mod.app
HC = ['2025_british', '2025_hungarian', '2025_spanish', '2025_canadian']


@app.local_entrypoint()
def cho():
    import pandas as pd
    t = pd.read_csv("../train.csv")
    hc = list(t.clip_id[t.track.isin(HC)])
    print(mod.knn_sim.remote(hc, hc, "cho"))
