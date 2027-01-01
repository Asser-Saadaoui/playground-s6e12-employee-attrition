from fast import *
O = np.load(R + "st/O.npy", mmap_mode="r"); names = json.load(open(R + "st/names.json")); src = np.array([x.split(":")[0] for x in names]); t0 = time.time()
pick = lambda s: np.where(np.isin(src, s))[0]
A = ["ours", "mamarin", "dimitrios", "vedant"]
cols = list(pick(A)); o, base = nested(np.asarray(O[:, cols])); note(f"base {len(cols)}", base, base, o); print("%.0f s" % (time.time() - t0), flush=True)
prev = base
for s in (["next2060", "yekenot"], ["samet"], ["giraffe"]):
    cols += list(pick(s)); o, f = nested(np.asarray(O[:, cols])); note(f"+ {s} -> {len(cols)}", f, prev, o); prev = f; print("%.0f s" % (time.time() - t0), flush=True)
for C in (0.002, 0.005):
    o, f = nested(np.asarray(O[:, cols]), C=C); note(f"  same, C={C}", f, prev, o)
print("%.0f s" % (time.time() - t0))
