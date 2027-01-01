from fast import *
O = np.load(R + "st/O.npy", mmap_mode="r"); names = json.load(open(R + "st/names.json")); src = np.array([x.split(":")[0] for x in names]); t0 = time.time()
A = list(np.where(np.isin(src, ["ours", "mamarin", "dimitrios", "vedant", "next2060", "yekenot", "samet"]))[0])
_, base = nested(np.asarray(O[:, A])); print(f"base {len(A)}: {base.mean():.6f}")
g = [i for i in np.where(src == "giraffe")[0]]
groups = {}
for i in g:
    k = names[i].split(":")[1].replace("giraffe_", ""); groups.setdefault(k.split("_")[0] if not k.startswith("pure") else "pure_hier", []).append(i)
for k, v in groups.items():
    o, f = nested(np.asarray(O[:, A + v])); note(f"+ {k} ({len(v)}: {', '.join(names[i].split(':')[1][8:26] for i in v[:3])})", f, base, o)
print("%.0f s" % (time.time() - t0))
