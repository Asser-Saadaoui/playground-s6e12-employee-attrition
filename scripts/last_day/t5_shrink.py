"""Less noise in the stack weights? Quadratic form around the all-data fit, sums per part, so each rule costs milliseconds. Base folds + two other splits. Unit 0.00001 AUC."""
from gate13 import *; from scipy.optimize import nnls
which = sys.argv[1]; t0 = time.time(); X = np.asarray(np.load(D + f"X{which}.npy")); names = json.load(open(D + f"X{which}.json")); p = X.shape[1]; w0 = fit_lr(X, y, .02); z0 = (X @ w0[:-1] + w0[-1]).astype(np.float64); q0 = 1 / (1 + np.exp(-z0)); s0 = q0 * (1 - q0); u0 = z0 + (y - q0) / s0
SP = [fold.astype(int), np.asarray(splits(7)).astype(int), np.asarray(splits(17)).astype(int)]; cell = SP[0] * 25 + SP[1] * 5 + SP[2]; H, c = np.zeros((125, p, p)), np.zeros((125, p)); mu = (X * s0[:, None]).sum(0) / s0.sum()
for j in range(125): i = np.where(cell == j)[0]; B_ = X[i].astype(np.float64); s = s0[i]; B_ -= (B_ * s[:, None]).sum(0) / s.sum(); H[j] = (B_ * s[:, None]).T @ B_; c[j] = B_.T @ (s * (u0[i] - w0[-1]))   # centred inside each part: no intercept left
HT, cT = H.sum(0), c.sum(0); idx = np.arange(125); part = [idx // 25, idx // 5 % 5, idx % 5]
def ev(method, tag, ref=None):
    out = []
    for sp in range(3):
        f = []
        for k in range(5): m = part[sp] == k; w = method(HT - H[m].sum(0), cT - c[m].sum(0)); r = SP[sp] == k; f.append(auc_(X[r] @ w.astype(np.float32), y[r]))
        out.append(f)
    out = np.array(out); d = (out - (out if ref is None else ref)) * 1e5; print(f"{tag:<52} CV {out[0].mean():.6f} | " + " | ".join(f"{v.mean():+.2f} {int((v > 0).sum())}/5" for v in d) + f" [{time.time() - t0:.0f} s]", flush=True); return out
def famof(x):
    x = x.lower()
    if any(v in x for v in ("gpt2", "reader3")): return "gpt2"
    if any(v in x for v in ("gen_tf", "gtf", "toktf", "causal", "gru", "lstm", "hybrid", "gentf", "fieldllr", "small28", "fast_d192", "fo10", "surp", "hybgen", "discft", "recgen")): return "gen"
    if any(v in x for v in ("realmlp", "rmlp", "tabm", "mlp", "nn_")): return "mlp"
    if any(v in x for v in ("glm_", "points", "stumps", "gam", "ebm", "hierglm", "d1_raw", "lr_")) and "xgb" not in x and "lgb" not in x: return "lin"
    return "tree"
fam = np.array([famof(v) for v in names]); I = np.eye(p)
ridge = lambda C: (lambda H, c: np.linalg.solve(H + I / C, c))
def togroup(C, C0=1.): G = np.array([(fam == g) / (fam == g).sum() for g in dict.fromkeys(fam)]).T; T = np.hstack([G, I]); pen = np.r_[np.full(G.shape[1], 1 / C0), np.full(p, 1 / C)]; return lambda H, c: T @ np.linalg.solve(T.T @ H @ T + np.diag(pen), T.T @ c)
nonneg = lambda C: (lambda H, c: (lambda L: nnls(L.T, np.linalg.solve(L, c), maxiter=5000)[0])(np.linalg.cholesky(H + I / C)))
def famridge(cs): pen = np.diag([1 / cs[g] for g in fam]); return lambda H, c: np.linalg.solve(H + pen, c)
def sub(C, share, m=60, seed=0):
    rng = np.random.default_rng(seed); S = [np.sort(rng.choice(p, int(share * p), replace=False)) for _ in range(m)]
    def f(H, c):
        w = np.zeros(p)
        for q in S: w[q] += np.linalg.solve(H[np.ix_(q, q)] + np.eye(len(q)) / C, c[q]) / m
        return w
    return f
print(p, "columns, families", {g: int((fam == g).sum()) for g in dict.fromkeys(fam)}, "%.0f s" % (time.time() - t0)); C0 = .01 if p < 100 else .003; b = ev(ridge(C0), f"now: ridge C={C0}")
for C in (.03, .003, .001): ev(ridge(C), f"ridge C={C}", b)
for C in (.01, .003, .001, .0003): ev(togroup(C), f"shrink to the family means C={C}", b)
for C in (1., .01): ev(nonneg(C), f"no negative weights C={C}", b)
for sh in (.7, .4): ev(sub(.03, sh), f"mean of 60 stacks on {sh:.0%} of the columns", b)
ev(famridge(dict(gpt2=.1, gen=.01, mlp=.01, lin=.003, tree=.003)), "GPT-2 readers almost free, trees and linear tight", b); ev(famridge(dict(gpt2=1., gen=.003, mlp=.003, lin=.001, tree=.001)), "the same, stronger", b)
