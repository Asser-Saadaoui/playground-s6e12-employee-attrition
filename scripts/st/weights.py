"""Ways to set the weights, first-level members. Sums per base fold (quadratic form around the all-data fit), so each idea costs milliseconds. CV on whole base folds."""
from clean import *
from scipy.optimize import nnls
cols = SETS["+ giraffe trees"]; names_ = [nk[i] for i in cols]; X = np.asarray(A[:, cols]); p = len(cols); w0 = fit_lr(X, y, .05); z0 = (X @ w0[:-1] + w0[-1]).astype(np.float64); q0 = 1 / (1 + np.exp(-z0)); s0 = q0 * (1 - q0); u0 = z0 + (y - q0) / s0
HF, cF = np.zeros((5, p, p)), np.zeros((5, p)); I = [np.where(fold == k)[0] for k in range(5)]
for k in range(5):
    B_ = X[I[k]].astype(np.float64); s = s0[I[k]]; mu = (B_ * s[:, None]).sum(0) / s.sum(); B_ -= mu; HF[k] = (B_ * s[:, None]).T @ B_; cF[k] = B_.T @ (s * u0[I[k]])
XF, YF = [X[i] for i in I], [YB[i] for i in I]
def ev(method, tag, base=None):
    f = []
    for k in range(5):
        H, c = HF.sum(0) - HF[k], cF.sum(0) - cF[k]; w = method(H, c); o = np.argsort(XF[k] @ w.astype(np.float32)); q = YF[k][o]; P_ = q.sum(); f.append((np.nonzero(q)[0].astype(float).sum() + P_ - P_ * (P_ + 1) / 2) / (P_ * (len(q) - P_)))
    f = np.array(f); d = (f - (f if base is None else base)) * 1e5; print(f"{tag:<58}{f.mean():.6f}  {d.mean():+5.1f}  {d.round(0).astype(int).tolist()}", flush=True); return f
fam = np.array(["net" if any(v in x for v in ("gen_tf", "causal", "gru", "lstm", "hybrid", "fast_d192", "gpt2", "gentf", "fieldllr")) else "mlp" if any(v in x for v in ("realmlp", "rmlp", "tabm")) else "lin" if any(v in x for v in ("glm_", "points", "stumps", "gam", "ebm", "hierglm", "d1_raw")) and "xgb" not in x and "lgb" not in x else "tree" for x in names_])
def ridge0(C): return lambda H, c: np.linalg.solve(H + np.eye(p) / C, c)
def togroup(C, groups, C0=1.):                                                         # shrink towards the mean of the family, the family means almost free
    G = np.array([(groups == g) / (groups == g).sum() for g in dict.fromkeys(groups)]).T; T = np.hstack([G, np.eye(p)]); pen = np.r_[np.full(G.shape[1], 1 / C0), np.full(p, 1 / C)]; return lambda H, c: T @ np.linalg.solve(T.T @ H @ T + np.diag(pen), T.T @ c)
def nonneg(C, l1=0.): return lambda H, c: (lambda L: nnls(L.T, np.linalg.solve(L, c - l1))[0])(np.linalg.cholesky(H + np.eye(p) / C))
def eb(a):                                                                              # shrink each direction by its own evidence, smoothed over neighbours
    def f(H, c):
        h, V = np.linalg.eigh(H); t = V.T @ c / np.sqrt(h); o = np.argsort(-h); e = t[o] ** 2; e[0] = 1e9; sm = np.array([np.mean(e[max(1, j - a):j + a + 1]) for j in range(p)]); k = np.clip(1 - 1 / sm, 0, 1); k[0] = 1; g = np.empty(p); g[o] = k; return V @ (g * t / np.sqrt(h))
    return f
print("families:", {g: int((fam == g).sum()) for g in dict.fromkeys(fam)}); b = ev(ridge0(.05), "ridge towards 0, C=0.05")
for C in (.5, .2, .02, .01, .005): ev(ridge0(C), f"ridge towards 0, C={C}", b)
for C in (.05, .02, .01, .005, .002): ev(togroup(C, fam), f"ridge towards family means, C={C}", b)
for C in (.02, .005): ev(togroup(C, np.array([x.split(':')[0] for x in names_])), f"ridge towards source means, C={C}", b); ev(togroup(C, np.array(["all"] * p)), f"ridge towards one common mean, C={C}", b)
for C in (1., .05): ev(nonneg(C), f"no negative weights, C={C}", b)
for a_ in (3, 8): ev(eb(a_), f"shrink by evidence, window {a_}", b)
