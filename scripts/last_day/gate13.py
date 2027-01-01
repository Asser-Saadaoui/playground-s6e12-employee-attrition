"""Gain of new columns on top of file 13 (65 columns): base folds + two other splits. Unit 0.00001 AUC. Pass = at least +1 and 4 of 5 folds."""
import sys, os, json, time, numpy as np; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../st"))
from fast import fit_lr, splits, R
D = R + "last_day/"; X0 = np.load(D + "X13.npy", mmap_mode="r"); y, fold = np.load(D + "yf.npy"); y = y.astype(np.int8); fold = fold.astype(np.int8); n = len(y); nmX = json.load(open(D + "X13.json"))
def auc_(s, t): o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1); q = t > 0; p = q.sum(); return (r[q].sum() - p * (p + 1) / 2) / (p * (len(s) - p))
def fauc(s): return np.array([auc_(s[fold == k], y[fold == k]) for k in range(5)])
def lo(v):
    v = np.asarray(v, np.float64); return np.log(np.clip(v, 1e-7, 1 - 1e-7) / (1 - np.clip(v, 1e-7, 1 - 1e-7))) if v.min() >= 0 and v.max() <= 1 else v
def std(o, t=None):
    """standardise inside each base fold; the test column on the mean train scale"""
    o = np.asarray(o, np.float64); mu, sd = np.array([o[fold == k].mean() for k in range(5)]), np.array([o[fold == k].std() for k in range(5)]); a = ((o - mu[fold]) / sd[fold]).astype(np.float32); return a, None if t is None else ((np.asarray(t, np.float64) - mu.mean()) / sd.mean()).astype(np.float32)
_ref = {}
def run(X, s, C):
    g = fold if s is None else splits(s); w = None; out = []
    for k in range(5): a = g != k; w = fit_lr(X[a], y[a], C, w); out.append(auc_(X[~a] @ w[:-1], y[~a]))
    return np.array(out), w
def gate(tag, cols, seeds=(None, 7, 17), C=.01, base=None):
    B = np.asarray(X0) if base is None else base; X = np.hstack([B] + [np.asarray(c, np.float32).reshape(n, -1) for c in cols]) if len(cols) else B; line = []
    for s in seeds:
        key = (s, C, id(base) if base is not None else 0)
        if key not in _ref: _ref[key] = run(B, s, C)[0]
        o, w = run(X, s, C); d = (o - _ref[key]) * 1e5; line.append(f"{d.mean():+.2f} {int((d > 0).sum())}/5" + (f" {d.round(1).tolist()} CV {o.mean():.6f}" if s is None else ""))
    k = X.shape[1] - B.shape[1]; print(f"{tag:<44} {' | '.join(line)} | w {w[B.shape[1]:-1].round(3).tolist() if k <= 8 else k}", flush=True)
