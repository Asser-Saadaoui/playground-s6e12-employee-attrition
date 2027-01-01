"""Which of our columns depends on the 10-fold halves? Yardstick without our models: three honest files by three different people. Then the label test for our own three models alone."""
import sys; sys.argv = sys.argv[:1] + ["62"]; from gate13 import *; from sklearn.model_selection import StratifiedKFold; t0 = time.time(); X = np.asarray(X0); f10 = np.zeros(n, int)
for k, (_, b) in enumerate(StratifiedKFold(10, shuffle=True, random_state=42).split(y, y)): f10[b] = k
h = f10 % 2 == 0; rnd = np.random.default_rng(1).random(n) < .5; ours = [nmX.index("ours:" + k) for k in ("points", "stumps", "trees")]
def jump(cols, ref, half):
    W = X[:, ref].astype(np.float64); P = np.column_stack([np.ones(n), W, W ** 2, W[:, -1] ** 3]); s = np.zeros(len(cols))
    for k in range(5):
        r = np.where(fold == k)[0]; V = X[np.ix_(r, cols)].astype(np.float64); e = V - P[r] @ np.linalg.lstsq(P[r], V, rcond=None)[0]; a = half[r]
        for w in (e, e * P[r][:, [3]]): s += (w[a].mean(0) - w[~a].mean(0)) ** 2 / (w[a].var(0) / a.sum() + w[~a].var(0) / (~a).sum())
    return s
other = [nmX.index(k) for k in nmX if k in ("mamarin:xgb_d3_value_te", "vedant:gpt2", "yekenot:realmlp")]; print("yardstick:", [nmX[j] for j in other]); allc = [j for j in range(65) if j not in other]
a, r_, b = jump(allc, other, h), jump(allc, other, rnd), jump(allc, ours, h); print(f"{'':<40}new yardstick   random halves   our three models as yardstick")
for i in np.argsort(-a): print(f"{nmX[allc[i]]:<40}{a[i]:10.0f} {r_[i]:14.0f} {b[i]:20.0f}") if a[i] > 25 or allc[i] in ours or i in np.argsort(-a)[:12] else None
print("above 30 with the new yardstick: %d of %d | with ours: %d" % ((a > 30).sum(), len(allc), (b > 30).sum())); print("%.0f s" % (time.time() - t0))
