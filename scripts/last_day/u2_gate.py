"""Gate for new public files: 10-fold sign, then gain on top of file 13 with one penalty (as before) and with penalties per family. Rule: at least +1 and 4 of 5 folds on our split.
python u2_gate.py name=oof.npy,test.npy[,family] ...   ('+' joins all in one more test)"""
from gate13 import *; from sklearn.model_selection import StratifiedKFold; t0 = time.time(); args = sys.argv[1:]
f10 = np.zeros(n, int)
for k, (_, b) in enumerate(StratifiedKFold(10, shuffle=True, random_state=42).split(y, y)): f10[b] = k
own = [nmX.index("ours:" + k) for k in ("points", "stumps", "trees")]; OW = np.asarray(X0[:, own]).astype(np.float64); Y13 = np.load(D + "Y13.npy", mmap_mode="r")
def sign(v):
    s = 0
    for k in range(5):
        r = np.where(fold == k)[0]; P = OW[r]; P = np.column_stack([np.ones(len(r)), P, P ** 2, P[:, 2] ** 3]); e = v[r] - P @ np.linalg.lstsq(P, v[r], rcond=None)[0]; h = f10[r] % 2 == 0
        for u in (e, e * P[:, 3]): s += (u[h].mean() - u[~h].mean()) ** 2 / (u[h].var() / h.sum() + u[~h].var() / (~h).sum())
    return s
cols, fams_ = {}, {}
for a in args:
    if a == "+": continue
    nm, f = a.split("=", 1); f = f.split(","); o, v = np.load(f[0], allow_pickle=False).ravel(), np.load(f[1], allow_pickle=False).ravel(); assert len(o) == n and len(v) == 299867 and np.isfinite(o).all() and np.isfinite(v).all(); cols[nm] = std(lo(o), lo(v)); fams_[nm] = f[2] if len(f) > 2 else "mlp"
    r = np.corrcoef(cols[nm][0][::7], X0[::7, own[2]])[0, 1]; print(f"{nm:<34} alone {fauc(cols[nm][0]).mean():.5f} | 10-fold sign {sign(cols[nm][0].astype(np.float64)):.0f} | agreement with our trees: train {r:.4f}, test {np.corrcoef(cols[nm][1], Y13[:, own[2]])[0, 1]:.4f} | spread test/train {cols[nm][1].std() / cols[nm][0].std():.4f}", flush=True)
for k, c in cols.items(): gate("+ " + k, [c[0]])
if "+" in args and len(cols) > 1: gate(f"+ all {len(cols)}", [c[0] for c in cols.values()])
np.savez(D + "new_cols.npz", names=np.array(list(cols)), fam=np.array([fams_[k] for k in cols]), oof=np.stack([c[0] for c in cols.values()], 1), test=np.stack([c[1] for c in cols.values()], 1)); print("%.0f s" % (time.time() - t0))
