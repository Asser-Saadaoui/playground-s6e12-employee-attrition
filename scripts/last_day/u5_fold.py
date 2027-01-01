"""Second label test: has a file seen the labels of the whole scored fold? For a row of fold k, compare a correction learned from other rows of fold k with one learned from the same number of rows of another fold.
An honest 5-fold file was trained on the other folds only, so it must clearly prefer the other fold (z far below 0). A file that has seen everything has no preference (z near 0)."""
import sys; sys.argv = sys.argv[:1] + ["62"]; from gate13 import *; import pandas as pd; sys.path.insert(0, R + "st"); from wide import A, nk, T10; t0 = time.time()
X = np.asarray(X0); P13 = np.load(D + "P13.npy"); p = 1 / (1 + np.exp(-P13)); q = p * (1 - p); e = y - p
tr = pd.read_csv([os.path.join(r, x) for r, _, fs in os.walk(R + "data") for x in fs if x == "train.csv"][0]); Z = []
for c in [c for c in tr if c not in ("id", "attrition")]: v = tr[c] if tr[c].nunique() <= 60 else pd.qcut(tr[c], 40, labels=False, duplicates="drop"); Z.append(pd.get_dummies(v.astype(str), dtype=np.float32).to_numpy())
Z = np.hstack(Z); Z = Z[:, Z.sum(0) > 300]; ch = np.random.default_rng(1).integers(0, 5, n); I = np.eye(Z.shape[1]) * 60; S = {}
for k in range(5):
    for c in range(5): r = np.where((fold == k) & (ch == c))[0]; v = Z[r]; S[k, c] = ((v * q[r][:, None]).T @ v, v.T @ e[r])
rin, rout = np.zeros(n, np.float32), np.zeros(n, np.float32)
for c in range(5):
    B_ = {k: np.linalg.solve(sum(S[k, d][0] for d in range(5) if d != c) + I, sum(S[k, d][1] for d in range(5) if d != c)).astype(np.float32) for k in range(5)}
    for k in range(5): r = np.where((fold == k) & (ch == c))[0]; rin[r] = Z[r] @ B_[k]; rout[r] = np.mean([Z[r] @ B_[j] for j in range(5) if j != k], 0)
one = np.zeros(n, np.float32)
for c in range(5):
    for k in range(5): r = np.where((fold == k) & (ch == c))[0]; j = (k + 1) % 5; H, g = sum(S[j, d][0] for d in range(5) if d != c), sum(S[j, d][1] for d in range(5) if d != c); one[r] = Z[r] @ np.linalg.solve(H + I, g).astype(np.float32)
G = np.hstack([X, np.ones((n, 1), np.float32)]).astype(np.float64); HH = (G * q[:, None]).T @ G + np.eye(66) * 1e-3; dr = (rin - one).astype(np.float64)
def pref(v, drop=None):
    v = np.asarray(v).astype(np.float64); keep = [j for j in range(66) if j != drop]; w = np.linalg.solve(HH[np.ix_(keep, keep)], (G[:, keep] * q[:, None]).T @ v); u = v - G[:, keep] @ w; t = q * u * dr; s = np.sqrt((q * u ** 2).sum()); return t.sum() / np.sqrt((t ** 2).sum()), (q * u * rin).sum() / s / np.sqrt((q * rin ** 2).sum()), (q * u * one).sum() / s / np.sqrt((q * one ** 2).sum())
print("z = preference for the scored fold | correlation with the correction from the scored fold | from another fold")
for i, k in enumerate(np.load(D + "new_cols.npz")["names"]): a = pref(np.load(D + "new_cols.npz")["oof"][:, i]); print(f"NEW      {str(k):<36} z {a[0]:6.1f} | {a[1]:+.4f} | {a[2]:+.4f}")
for j in (*range(3), *range(9, 14), 18, *range(45, 65)): a = pref(X[:, j], j); print(f"honest   {nmX[j]:<36} z {a[0]:6.1f} | {a[1]:+.4f} | {a[2]:+.4f}")
for i in range(len(nk)):
    if nk[i] in T10: a = pref(np.asarray(A[:, i])); print(f"10 folds {nk[i]:<36} z {a[0]:6.1f} | {a[1]:+.4f} | {a[2]:+.4f}")
np.savez(D + "corr_fold.npz", rin=rin, one=one); print("%.0f s" % (time.time() - t0))
