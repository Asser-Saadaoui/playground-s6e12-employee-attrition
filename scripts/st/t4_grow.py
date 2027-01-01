"""How does the gain in the stack grow with the number of small networks? python t4_grow.py one|two  (all subsets of that size)"""
import itertools, sys
from nets import *
z = np.load(R + "seq/out_t4/small_networks.npz"); o, t = z["oof"], z["test"]; size = {"one": 1, "two": 2}[sys.argv[1]]; part = [int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else None
sets = [s for s in itertools.combinations(range(len(o)), size)]; sets = sets if part is None else [sets[i] for i in part]
out = compare({"networks " + "+".join(map(str, s)): two(o[list(s)].mean(0), t[list(s)].mean(0)) for s in sets}); b = out.pop("base")
print(f"MEAN GAIN with {size} network(s): {np.mean([(v - b).mean() for v in out.values()]) * 1e5:+.2f} x1e-5 over {len(out)} choices")
