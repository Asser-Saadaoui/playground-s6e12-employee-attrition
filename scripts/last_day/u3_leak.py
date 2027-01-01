"""Is the gain of a new file real on the test rows?
1) jump between the halves of our folds: real 10-fold halves against 10 random halvings (control).
2) log-likelihood gain on hidden train rows (measured) against the gain that the model itself expects on the test rows (KL, no labels). Honest file: about the same. Fake gain: much smaller on test.
Calibrated with members we know: honest 5-fold files and 10-fold files."""
import sys; sys.argv = sys.argv[:1] + ["62"]; from gate13 import *; sys.path.insert(0, R + "st"); from wide import A, B, nk, T10; from sklearn.model_selection import StratifiedKFold; t0 = time.time()
Y0 = np.load(D + "Y13.npy", mmap_mode="r"); z = np.load(D + "new_cols.npz"); new = {str(k): (z["oof"][:, i], z["test"][:, i]) for i, k in enumerate(z["names"])}; X = np.asarray(X0); Y = np.asarray(Y0)
own = [nmX.index("ours:" + k) for k in ("points", "stumps", "trees")]; OW = X[:, own].astype(np.float64); PO = np.column_stack([np.ones(n), OW, OW ** 2, OW[:, 2] ** 3]); halves = []
f10 = np.zeros(n, int)
for k, (_, b) in enumerate(StratifiedKFold(10, shuffle=True, random_state=42).split(y, y)): f10[b] = k
def sign(v, h, detail=False):
    out = []
    for k in range(5):
        r = np.where(fold == k)[0]; P = PO[r]; e = v[r] - P @ np.linalg.lstsq(P, v[r], rcond=None)[0]; q = h[r]
        out.append(sum((u[q].mean() - u[~q].mean()) ** 2 / (u[q].var() / q.sum() + u[~q].var() / (~q).sum()) for u in (e, e * P[:, 3])))
    return out if detail else sum(out)
rng = np.random.default_rng(0); R_ = [rng.random(n) < .5 for _ in range(6)]; H10 = f10 % 2 == 0; real = [f10 == k for k in range(10)]; print("10-fold parts inside our folds:", [sorted(set(f10[fold == k])) for k in range(5)])
for nm, (o, t) in new.items(): print(f"{nm}: jump at the 10-fold border {np.round(sign(o.astype(np.float64), H10, True), 1).tolist()} (per fold) | random borders {[round(sign(o.astype(np.float64), h)) for h in R_]}", flush=True)
def soft(a): return np.logaddexp(0, a)
def test(tag, o, t, drop=None):
    keep = [j for j in range(X.shape[1]) if j != drop]; X1, Y1 = X[:, keep], Y[:, keep]; XX, YY = np.hstack([X1, o[:, None]]), np.hstack([Y1, t[:, None]]); g = [[], [], []]; w0 = w1 = None
    for k in range(5):
        a = fold != k; b = ~a; w0, w1 = fit_lr(X1[a], y[a], .01, w0), fit_lr(XX[a], y[a], .01, w1); s0, s1 = X1[b] @ w0[:-1] + w0[-1], XX[b] @ w1[:-1] + w1[-1]; v0, v1 = Y1 @ w0[:-1] + w0[-1], YY @ w1[:-1] + w1[-1]
        kl = lambda p0, p1: (lambda p: p * (p1 - p0) - soft(p1) + soft(p0))(1 / (1 + np.exp(-p1)))
        g[0].append(((y[b] * s1 - soft(s1)) - (y[b] * s0 - soft(s0))).mean() * 1e5); g[1].append(kl(s0, s1).mean() * 1e5); g[2].append(kl(v0, v1).mean() * 1e5)
    m, e, h = np.mean(g, 1); print(f"{tag:<44} gain measured on hidden train rows {m:+6.2f} | expected there {e:5.2f} | expected on test rows {h:5.2f} | test/measured {h / m:5.2f} | weight {w1[-2]:.3f}", flush=True)
for nm, (o, t) in new.items(): test("NEW " + nm, o, t)
for nm in ("vedant:gpt2", "next2060:gpt2_own", "gpt2_bag19", "small28", "reader3"): j = nmX.index(nm); test("honest 5 folds: " + nm, X[:, j], Y[:, j], j)
for nm in ("samet:fo10_mean", "samet:fieldllr_lr", "giraffe:giraffe_k34_lgb_hpvte_nll", "giraffe:giraffe_k52_lgb_parzen_knn", "giraffe:giraffe_pure_hierboost_xgb3"): j = nk.index(nm); test("10 folds: " + nm, np.asarray(A[:, j]), np.asarray(B[:, j]))
print("%.0f s" % (time.time() - t0))
