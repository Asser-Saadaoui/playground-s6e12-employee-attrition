"""The winners' recipe: EVERY honest 5-fold file, no selection, one L2 logistic regression; C is chosen inside the training folds.
python wide.py <set> <inputs: logit|rank> <rows: all|hard>   (sets: 46, 62, wide, wide+ours)"""
import sys; from new import *
from scipy.special import logit
T10 = {k for k, v in json.load(open(R + "st/tenfold_all.json")).items() if v[0] > 45}
first = lambda i: not nk[i].startswith("tok") and nk[i] not in T10 and "k60_manifold" not in nk[i]
B62 = [i for i in SETS["+ giraffe trees"] if nk[i] not in T10]; WIDE = [i for i in range(len(nk)) if first(i)]
CS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 3e-1]
def rk(v, f=None):
    """rank -> log-odds, inside each fold for the train rows"""
    out = np.empty(len(v), np.float32)
    for q in ([np.arange(len(v))] if f is None else [np.where(f == k)[0] for k in range(5)]): r = np.empty(len(q)); r[np.argsort(v[q], kind="stable")] = np.arange(len(q)); out[q] = logit((r + .5) / len(q))
    return out / 1.8138
def table(name, inp="logit"):
    cols = {"46": b46, "62": B62, "wide": WIDE, "wide+ours": WIDE}[name]; X, Y = np.asarray(A[:, cols]), np.asarray(B[:, cols])
    if name.endswith("ours"):
        from nets import small_all, enc_bag; import glob
        L = own(); X = np.hstack([X] + [c[0][:, None] for c in L]); Y = np.hstack([Y] + [c[1][:, None] for c in L])
    if inp == "rank": X = np.stack([rk(X[:, j], fold) for j in range(X.shape[1])], 1); Y = np.stack([rk(Y[:, j]) for j in range(Y.shape[1])], 1)
    return X, Y
if __name__ == "__main__":
    t0 = time.time(); name, inp, rows = sys.argv[1:4]; X, Y = table(name, inp); hard = np.ones(n, bool)
    if rows == "hard": s = X[:, :46].mean(1); hard = s > np.quantile(s, .4)
    S = {}
    def f_(out): # out: folds left out
        a = ~np.isin(fold, out) & hard; w = None; r = {}
        for C in CS: w = fit_lr(X[a], y[a], C, w); r[C] = {k: auc(X @ w[:-1], fold == k) for k in out}
        return r
    one = {k: f_((k,)) for k in range(5)}; two_ = {}
    print(f"{name} {inp} {rows}: {X.shape[1]} columns | CV per C: " + " ".join(f"{C:g}:{np.mean([one[k][C][k] for k in range(5)]):.6f}" for C in CS) + f" [{time.time() - t0:.0f} s]", flush=True)
    for a in range(5):
        for b in range(a + 1, 5): two_[a, b] = f_((a, b))
    pick = []; res = []
    for k in range(5): inner = {C: np.mean([two_[min(j, k), max(j, k)][C][j] for j in range(5) if j != k]) for C in CS}; c = max(inner, key=inner.get); pick.append(c); res.append(one[k][c][k])
    json.dump(dict(one={k: {str(c): v[k] for c, v in r.items()} for k, r in one.items()}, nested=res, pick=pick), open(R + f"st/wide_{name}_{inp}_{rows}.json", "w"))
    print(f"   C chosen inside the folds {pick}: CV {np.mean(res):.6f} {[round(v, 5) for v in res]} [{time.time() - t0:.0f} s]", flush=True)
