"""Fast nested stacking. Members are kept as log-odds (float32) in one cache; each is standardised inside its fold, the test column by its own mean and spread."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "8"); os.environ.setdefault("OPENBLAS_NUM_THREADS", os.environ["OMP_NUM_THREADS"])
import glob, json, time
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"
_c = R + "st/base.npz"
if not os.path.exists(_c):
    _t = pd.read_csv(R + "data/train.csv", usecols=["id", "attrition"]); _y = (_t.attrition == "Yes").to_numpy().astype(np.int8); _f = np.zeros(len(_y), np.int8)
    for k, (_, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(_y, _y)): _f[b] = k
    np.savez(_c, y=_y, fold=_f, id=_t.id.to_numpy(), tid=pd.read_csv(R + "data/test.csv", usecols=["id"]).id.to_numpy())
_z = np.load(_c); y, fold, ID, TID = _z["y"].astype(np.float32), _z["fold"], _z["id"], _z["tid"]; n, m = len(y), len(TID)
YB = y > 0


def auc(s, rows=None):
    s, q = (s, YB) if rows is None else (s[rows], YB[rows])
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1); p = q.sum()        # ties are rare in stacked scores
    return (r[q].sum() - p * (p + 1) / 2) / (p * (len(s) - p))


def logodds(v):
    v = np.asarray(v, np.float64).ravel()
    return v


def standard(o, t):
    o = np.asarray(o, np.float64); out = np.empty(n, np.float32)
    for k in range(5):
        q = fold == k; out[q] = (o[q] - o[q].mean()) / o[q].std()
    t = np.asarray(t, np.float64)
    return out, ((t - t.mean()) / t.std()).astype(np.float32)


def splits(seed):
    p = R + f"st/split_{seed}.npy"
    if not os.path.exists(p):
        g = np.zeros(n, np.int8)
        for k, (_, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(y, y)): g[b] = k
        np.save(p, g)
    return np.load(p)


def fit_lr(X, t, C, w=None, pen=None, tol=1e-7, iters=25):
    """Logistic regression, L2 penalty 1/C (not on the constant), Newton steps. X (rows, p) float32. pen: factor per column."""
    p = X.shape[1]; w = np.r_[np.zeros(p), np.log(t.mean() / (1 - t.mean()))] if w is None else w.copy()
    lam = np.r_[np.full(p, 1 / C) * (1 if pen is None else pen), 0]
    for it in range(iters):
        H, g = np.zeros((p + 1, p + 1)), lam * w
        for i in range(0, len(X), 70000):
            A = X[i:i + 70000]; z = A @ w[:-1].astype(np.float32) + np.float32(w[-1]); q = 1 / (1 + np.exp(-z)); s = q * (1 - q); e = q - t[i:i + 70000]
            B = A * np.sqrt(s)[:, None]; H[:p, :p] += B.T @ B; c = (A * s[:, None]).sum(0); H[:p, p] += c; H[p, :p] += c; H[p, p] += s.sum()
            g[:p] += A.T @ e; g[p] += e.sum()
        d = np.linalg.solve(H + np.diag(lam), g); w -= d
        if np.abs(d).max() < tol * 100: break
    return w


def nested(X, C=0.02, seed=7, pen=None):
    g = splits(seed); out = np.empty(n); f = []; w = None
    for k in range(5):
        a = g != k; w = fit_lr(X[a], y[a], C, w, pen); b = ~a; out[b] = X[b] @ w[:-1] + w[-1]; f.append(auc(out, b))
    return out, np.array(f)


def note(tag, f, base, o=None):
    d = (f - base) * 1e5
    print(f"{tag:<44} fold AUC {f.mean():.6f}" + (f" | all {auc(o):.6f}" if o is not None else "") + f" | gain x1e-5: {d.mean():+.2f}  parts {np.round(d, 1)}", flush=True)
