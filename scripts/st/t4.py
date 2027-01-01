"""Do our small networks (4 column orders, two T4, 27 December) help the stack of 74? python t4.py mean|four|tokens|sum"""
import sys
from nets import *
D = R + "seq/out_t4/"; what = sys.argv[1]
if what in ("mean", "four"):
    z = np.load(D + "small_networks.npz"); o, t = z["oof"], z["test"]; assert o.shape == (len(o), n) and t.shape == (len(o), m) and np.isfinite(o).all() and np.isfinite(t).all(); print("orders", z["order"].tolist(), "| recipe", z["recipe"], flush=True)
    if what == "mean": line("mean of 4 networks alone", o.mean(0)); compare({"mean of 4 networks": two(o.mean(0), t.mean(0))})
    else: compare({"4 networks, one column each": [two(a, b) for a, b in zip(o, t)]})
else:
    z = np.load(D + "small_networks_by_token.npz"); o, t = z["oof"].astype(np.float32), z["test"].astype(np.float32); print("tokens", o.shape, t.shape, flush=True)
    if what == "sum": line("sum over the tokens (8 or 4 networks)", o.sum(1)); compare({"sum over the tokens": two(o.sum(1), t.sum(1))})
    else: compare({"39 token columns": [two(o[:, j], t[:, j]) for j in range(o.shape[1]) if o[:, j].std() > 1e-6]})
