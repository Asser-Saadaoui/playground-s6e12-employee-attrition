"""Two stacker tricks of past winners on the clean 62: fit only on the hard rows (S6E11, 10th) and optimise the ranking directly (S6E9, 2nd). python hard.py hard|auc"""
import sys; from wide import *
t0 = time.time(); X = np.asarray(A[:, B62]); s0 = X.mean(1); base = []
W0 = {}
for k in range(5): a = fold != k; W0[k] = fit_lr(X[a], y[a], .01); base.append(auc(X @ W0[k][:-1], fold == k))
base = np.array(base); print(f"62 clean, usual regression: {base.mean():.6f} [{time.time() - t0:.0f} s]", flush=True)
def show(tag, f): d = (np.array(f) - base) * 1e5; print(f"{tag:<46} {np.mean(f):.6f} gain {d.mean():+.2f} {d.round(1).tolist()} [{time.time() - t0:.0f} s]", flush=True)
if sys.argv[1] == "hard":
    for q in (.2, .4, .6):
        f = []
        for k in range(5): a = (fold != k) & (s0 > np.quantile(s0, q)); w = fit_lr(X[a], y[a], .01, W0[k]); f.append(auc(X @ w[:-1], fold == k))
        show(f"fit on the {100 * (1 - q):.0f} % riskiest rows", f)
else:
    # smooth ranking loss: mean over all (Yes, No) pairs of log(1 + exp(-(si - sj)/h)); histogram of the scores -> exact enough with 4096 bins
    def grad(z, t, h, nb=4096):
        lo, hi = z.min(), z.max(); b = ((z - lo) / (hi - lo) * (nb - 1)).round().astype(np.int64); g = np.linspace(lo, hi, nb); P, N = np.bincount(b, t, nb), np.bincount(b, 1 - t, nb); D = np.arange(-(nb - 1), nb) * (g[1] - g[0]) / h; K = 1 / (1 + np.exp(np.clip(D, -50, 50))); V = K * (1 - K); L = np.logaddexp(0, -D)
        from scipy.signal import fftconvolve as fc
        # for a Yes at bin i: sum_j N_j K(i-j);  for a No at bin j: sum_i P_i K(i-j)
        kP = fc(N, K)[nb - 1:2 * nb - 1]; kN = fc(P, K[::-1])[nb - 1:2 * nb - 1]; vP = fc(N, V)[nb - 1:2 * nb - 1]; vN = fc(P, V[::-1])[nb - 1:2 * nb - 1]; M = P.sum() * N.sum(); loss = (P * fc(N, L)[nb - 1:2 * nb - 1]).sum() / M
        return loss, np.where(t > 0, -kP[b], kN[b]) / h / M, np.where(t > 0, vP[b], vN[b]) / h / h / M
    for h in (.5, 1.):
        f = []
        for k in range(5):
            a = fold != k; Xa, ta = X[a], y[a].astype(np.float64); w = W0[k][:-1].copy(); lam = 1 / .01 / len(Xa) / .147 * .147; best = None
            for it in range(8):
                l, g, v = grad((Xa @ w.astype(np.float32)).astype(np.float64), ta, h); r = lam * .147; G = Xa.T @ g.astype(np.float32) + r * w / .147 * .147; Q = Xa * np.sqrt(np.maximum(v, 0)).astype(np.float32)[:, None]; H = (Q.T @ Q).astype(np.float64) + r * np.eye(len(w)); st = np.linalg.solve(H, G); w = w - st
                if np.abs(st).max() < 1e-4: break
            f.append(auc(X @ w, fold == k))
        show(f"ranking loss, width {h}", f)
