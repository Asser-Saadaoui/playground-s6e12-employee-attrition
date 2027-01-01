"""Does a file know labels of the scored fold? Direct test.
Each of our folds has two 10-fold halves, a and b. For a row in half a, learn a small correction (one weight per value, ridge) from the labels of half b, and another one from the other rows of half a. Both are equally good guesses, made from the same number of rows.
An honest file cannot prefer one of them. A file that has seen the labels of the other half agrees more with the b-correction. z = that preference in standard errors; share = its size compared with the preference of a known 10-fold file (k34 = 1)."""
import sys; sys.argv = sys.argv[:1] + ["62"]; from gate13 import *; import pandas as pd; sys.path.insert(0, R + "st"); from wide import A, nk, T10, B62; from sklearn.model_selection import StratifiedKFold; t0 = time.time()
z_ = np.load(D + "new_cols.npz"); X = np.asarray(X0); P13 = np.load(D + "P13.npy"); p = 1 / (1 + np.exp(-P13)); q = p * (1 - p); e = y - p
tr = pd.read_csv([os.path.join(r, x) for r, _, fs in os.walk(R + "data") for x in fs if x == "train.csv"][0]); cols = [c for c in tr if c not in ("id", "attrition")]; Z = []
for c in cols:
    v = tr[c] if tr[c].nunique() <= 60 else pd.qcut(tr[c], 40, labels=False, duplicates="drop"); Z.append(pd.get_dummies(v.astype(str), dtype=np.float32).to_numpy())
Z = np.hstack(Z); Z = Z[:, Z.sum(0) > 300]; f10 = np.zeros(n, int); print(Z.shape[1], "value columns", flush=True)
for k, (_, b) in enumerate(StratifiedKFold(10, shuffle=True, random_state=42).split(y, y)): f10[b] = k
rng = np.random.default_rng(1); ch = rng.integers(0, 5, n)
def sums(r): v = Z[r]; return (v * q[r][:, None]).T @ v, v.T @ e[r]
def corrections(half):
    """half: array with 0/1 inside each fold, -1 = ignore. returns ra (own half, cross-fitted), rb (other half)"""
    ra, rb = np.zeros(n, np.float32), np.zeros(n, np.float32); I = np.eye(Z.shape[1]) * 60
    for k in range(5):
        S = {}
        for h in (0, 1):
            for c in range(5): S[h, c] = sums(np.where((fold == k) & (half == h) & (ch == c))[0])
        for h in (0, 1):
            Hh, gh = sum(S[h, c][0] for c in range(5)), sum(S[h, c][1] for c in range(5)); Ho, go = sum(S[1 - h, c][0] for c in range(5)), sum(S[1 - h, c][1] for c in range(5))
            for c in range(5): r = np.where((fold == k) & (half == h) & (ch == c))[0]; ra[r] = Z[r] @ np.linalg.solve(Hh - S[h, c][0] + I, gh - S[h, c][1]).astype(np.float32); rb[r] = Z[r] @ np.linalg.solve(Ho - S[1 - h, c][0] + I, go - S[1 - h, c][1]).astype(np.float32)
    return ra, rb
half = np.full(n, -1)
for k in range(5):
    top = np.argsort(-np.bincount(f10[fold == k], minlength=10))[:2]
    for h, t in enumerate(sorted(top)): half[(fold == k) & (f10 == t)] = h
ra, rb = corrections(half); ok = half >= 0; print("rows used %.1f %% [%.0f s]" % (ok.mean() * 100, time.time() - t0), flush=True); W = X[ok]; HX = (W * q[ok][:, None]).T @ np.hstack([W, np.ones((len(W), 1), np.float32)]); G = np.hstack([W, np.ones((len(W), 1), np.float32)]).astype(np.float64); HH = (G * q[ok][:, None]).T @ G + np.eye(66) * 1e-3; dr = (rb - ra)[ok].astype(np.float64); qo = q[ok]
def pref(v, drop=None):
    v = np.asarray(v)[ok].astype(np.float64); keep = [j for j in range(66) if j != drop]; w = np.linalg.solve(HH[np.ix_(keep, keep)], (G[:, keep] * qo[:, None]).T @ v); u = v - G[:, keep] @ w; t = qo * u * dr; return t.sum() / np.sqrt((t ** 2).sum()), t.sum() / np.sqrt((qo * u ** 2).sum() * (qo * dr ** 2).sum())
hon = [pref(X[:, j], j) for j in range(65)]; print("65 members of file 13 (known honest): z from %.1f to %.1f, mean %.2f, sd %.2f | correlation mean %.4f sd %.4f" % (min(v[0] for v in hon), max(v[0] for v in hon), np.mean([v[0] for v in hon]), np.std([v[0] for v in hon]), np.mean([v[1] for v in hon]), np.std([v[1] for v in hon])), flush=True)
for i in sorted(range(len(nk)), key=lambda i: nk[i]):
    if nk[i] in T10: a = pref(np.asarray(A[:, i])); print(f"10 folds  {nk[i]:<40} z {a[0]:6.1f} | correlation {a[1]:.4f}")
for i, k in enumerate(z_["names"]): a = pref(z_["oof"][:, i]); print(f"NEW       {str(k):<40} z {a[0]:6.1f} | correlation {a[1]:.4f}")
np.savez(D + "corr_ab.npz", ra=ra, rb=rb, half=half); print("%.0f s" % (time.time() - t0))
