"""Does the fill-in transformer help the stack of 74? python t_enc.py one|bags|mix"""
import sys
from nets import *
F = R + "seq/out_enc/encoder.npz"; z = np.load(F); o, t = z["oof"], z["test"]; rd = [str(r) for r in z["round"]]; assert o.shape[1] == n and t.shape[1] == m and np.isfinite(o).all() and np.isfinite(t).all(); w = sys.argv[1]
al = two(o.mean(0), t.mean(0)); q = np.load(R + "seq/out_t4/small_networks.npz"); sm = two(q["oof"].mean(0), q["test"].mean(0))
if w == "one": print("rounds", rd, flush=True); compare({f"network {i} ({rd[i]})": two(o[i], t[i]) for i in range(len(o))})
if w == "bags":
    line("mean of all", o.mean(0)); L = enc_bag(F, "labels"); S = enc_bag(F, "soft"); compare({"labels, mean of 4": two(*L[:2]), "soft, mean of 2": two(*S[:2]), "all 6, one mean": al, "labels + soft, two columns": [two(*L[:2]), two(*S[:2])]})
if w == "mix":
    a, b = o.mean(0), q["oof"].mean(0); line("plain mean: fill-in + small", a / a.std() + b / b.std()); compare({"small networks": sm, "fill-in + small, two columns": [al, sm]})
