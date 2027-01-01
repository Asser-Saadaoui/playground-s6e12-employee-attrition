"""The last untested public models (monya1, abulrob; first-level only) on top of file 13. Rule as before: at least +1 and 4 of 5 folds. 10-fold sign: about 10 = clean, above 30 = made on 10 folds."""
from gate13 import *; from sklearn.model_selection import StratifiedKFold; import glob
P13 = np.load(D + "P13.npy"); f10 = np.zeros(n, int); t0 = time.time()
for k, (_, b) in enumerate(StratifiedKFold(10, shuffle=True, random_state=42).split(y, y)): f10[b] = k
own = [nmX.index("ours:" + k) for k in ("points", "stumps", "trees")]; OW = np.asarray(X0[:, own]).astype(np.float64)
def sign(v):
    s = 0
    for k in range(5):
        r = np.where(fold == k)[0]; P = OW[r]; P = np.column_stack([np.ones(len(r)), P, P ** 2, P[:, 2] ** 3]); e = v[r] - P @ np.linalg.lstsq(P, v[r], rcond=None)[0]; h = f10[r] % 2 == 0
        for u in (e, e * P[:, 3]): s += (u[h].mean() - u[~h].mean()) ** 2 / (u[h].var() / h.sum() + u[~h].var() / (~h).sum())
    return s
cols = {}
for f in sorted(glob.glob(R + "bank_new/monya1_files/*_oof.npy") + glob.glob(R + "bank_new/abulrob_files/*_oof.npy")):
    t = f.replace("_oof.npy", "_test.npy")
    if not os.path.exists(t) or os.path.getsize(f) != 2798884 or os.path.getsize(t) != 1199596: print("incomplete:", f); continue
    o, v = np.load(f, allow_pickle=False).ravel(), np.load(t, allow_pickle=False).ravel(); nm = os.path.basename(f)[:-8]; cols[nm] = std(lo(o), lo(v)); j = sign(cols[nm][0].astype(np.float64)); c = float(np.corrcoef(cols[nm][1], np.load(D + "Y13.npy", mmap_mode="r")[:, own[2]])[0, 1]); print(f"{nm:<30} alone {fauc(cols[nm][0]).mean():.5f} | 10-fold sign {j:.0f} | agreement on test {c:.3f}", flush=True)
    if j > 30: del cols[nm]
for k, c in cols.items(): gate("+ " + k, [c[0]])
if len(cols) > 1: gate(f"+ all {len(cols)}", [c[0] for c in cols.values()])
print("%.0f s" % (time.time() - t0))
