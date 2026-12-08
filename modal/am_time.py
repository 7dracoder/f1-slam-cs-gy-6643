import modal, time
f = modal.Function.from_name("f1amatch", "fast")
t0 = time.time(); print(f.remote("sim", 0, 20, 30), round(time.time() - t0))
