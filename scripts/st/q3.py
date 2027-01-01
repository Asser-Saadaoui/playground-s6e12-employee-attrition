from fast import *
from leak4 import f10, G
names = json.load(open(R + "st/names.json")); O = np.load(R + "st/O.npy", mmap_mode="r"); X148 = np.asarray(O); src = np.array([x.split(":")[0] for x in names])
B = R + "bank/sametsssx_s6e12-oof-bank-glmboost-token-te/fo10_tokllr_"; L, LT = np.load(B + "oof.npy").astype(np.float32), np.load(B + "test.npy").astype(np.float32)
glob_ = (L - L.mean(0)) / (L.std(0) + 1e-6); per10 = np.empty_like(L)
for k in range(10): q = f10 == k; per10[q] = (L[q] - L[q].mean(0)) / (L[q].std(0) + 1e-6)
fo = [i for i, x in enumerate(names) if x.startswith("samet:fo10") or x == "samet:fieldllr_lr"]; no = [i for i in range(148) if i not in fo]
D10 = np.eye(10, dtype=np.float32)[f10][:, 1:]
def run(tag, X, base=None, C=10.):
    o, f = nested(X.astype(np.float32), C); note(tag, f, f if base is None else base, o); return o, f
t0 = time.time(); o0, b = run("148", X148)
run("148 + ten fold labels", np.hstack([X148, D10]), b); o1, _ = run("148 + tokens (standardised over all rows)", np.hstack([X148, glob_]), b); run("148 + tokens (standardised inside the 10 folds)", np.hstack([X148, per10]), b)
o2, c = run("148 without samet's fo10", X148[:, no], b); run("  the same + tokens", np.hstack([X148[:, no], glob_]), b); print("%.0f s" % (time.time() - t0))
np.savez(R + "st/q3.npz", o0=o0, o1=o1)
print("spread train / test of the token columns:", (L.std(0) / LT.std(0)).round(3).tolist()); print("mean difference in sd units:", ((L.mean(0) - LT.mean(0)) / LT.std(0)).round(3).tolist())
