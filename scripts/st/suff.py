"""Sums for quick stacking tests: quadratic form of the logistic loss around the all-member solution, in 20 random blocks."""
from fast import *
t0 = time.time(); O = np.load(R + "st/O.npy", mmap_mode="r"); names = json.load(open(R + "st/names.json")); P = len(names)
L = np.load(R + "bank/sametsssx_s6e12-oof-bank-glmboost-token-te/fo10_tokllr_oof.npy").astype(np.float32); L = (L - L.mean(0)) / (L.std(0) + 1e-6)
TE = np.load(R + "st/te.npz")["O"]; X = np.hstack([np.asarray(O), TE, L]).astype(np.float32); allnames = names + [f"te:{i}" for i in range(TE.shape[1])] + [f"tok:{i}" for i in range(L.shape[1])]
p = X.shape[1]; w0 = fit_lr(X[:, :P], y, 0.02); z0 = X[:, :P] @ w0[:-1] + w0[-1]; q = 1 / (1 + np.exp(-z0)); s = q * (1 - q); u = z0 + (y - q) / s; print("reference fit %.0f s, AUC in sample %.6f" % (time.time() - t0, auc(z0)))
g = np.empty(n, np.int16)
for k, (_, b) in enumerate(StratifiedKFold(20, shuffle=True, random_state=123).split(y, y)): g[b] = k
A = np.hstack([X, np.ones((n, 1), np.float32)]); H, c = np.zeros((20, p + 1, p + 1)), np.zeros((20, p + 1))
for k in range(20):
    i = np.where(g == k)[0]; B = A[i]; r = np.sqrt(s[i])[:, None]; C = (B * r).astype(np.float64); H[k] = C.T @ C; c[k] = B.astype(np.float64).T @ (s[i] * u[i])
np.savez(R + "st/suff.npz", H=H, c=c, g=g, names=np.array(allnames)); np.save(R + "st/X.npy", X); print("%.0f s" % (time.time() - t0), X.shape)
