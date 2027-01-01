from fast import *
O = np.load(R + "st/O.npy", mmap_mode="r"); names = json.load(open(R + "st/names.json")); src = np.array([x.split(":")[0] for x in names]); t0 = time.time()
A = list(np.where(np.isin(src, ["ours", "mamarin", "dimitrios", "vedant", "next2060", "yekenot", "samet"]))[0]); G = [i for i, x in enumerate(names) if "_k34_" in x or "_k52_" in x]
X = np.asarray(O[:, A]); TE = np.load(R + "st/te.npz")["O"]; L = np.load(R + "bank/sametsssx_s6e12-oof-bank-glmboost-token-te/fo10_tokllr_oof.npy").astype(np.float32); L = (L - L.mean(0)) / (L.std(0) + 1e-6); print("token evidence", L.shape)
g = np.asarray(O[:, G]); o, base = nested(X); note("base 71", base, base, o)
rng = np.random.default_rng(0); sh = rng.permutation(n)
for tag, E in (("+ 49 rates", TE), ("+ 39 token evidences", L), ("+ both", np.hstack([TE, L])), ("+ both, rows shuffled", np.hstack([TE, L])[sh]), ("+ k34, k52", g), ("+ k34, k52 + both", np.hstack([g, TE, L]))):
    o, f = nested(np.hstack([X, E])); note(tag, f, base, o); print("%.0f s" % (time.time() - t0), flush=True)
