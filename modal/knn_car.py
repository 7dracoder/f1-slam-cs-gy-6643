"""Car-held-out kNN: queries = every train clip of car clusters 18, 7, 0; DB = train without them; plus
query-query neighbours. EMB=1 -> raw DINOv2 full frame (knn.py), EMB=2 -> raw DINOv2 top crop, no car (knn2.py).
Both embeddings are untrained, so the held-out cars are truly unseen by the retrieval."""
import os, json, importlib
mod = importlib.import_module('knn' if os.environ.get('EMB', '1') == '1' else 'knn2')
app = mod.app


@app.local_entrypoint()
def car():
    hc = json.load(open("car_clips.json"))
    print(mod.knn_sim.remote(hc, hc, "car"))
