"""Cross-fitted expected test gain. Weights from 4/5 of the train AND test rows, scored on the other 1/5 of both.
naive: logistic regression on the train rows. aware: labels from train rows, spread from test rows (same objective as the score)."""
from expect import *
def newton(w, by, Bt, ridge, ybar, it=6):
    """max  by.w + c ybar - mean_test softplus(w x + c) - ridge/2 |w - 0|^2"""
    p = len(by); w = w.copy()
    for _ in range(it):
        g, H = np.zeros(p + 1), np.zeros((p + 1, p + 1)); N = len(Bt)
        for i in range(0, N, 60000):
            X = Bt[i:i + 60000]; q = 1 / (1 + np.exp(-(X @ w[:-1].astype(np.float32) + np.float32(w[-1])))); v = q * (1 - q); C = X * np.sqrt(v)[:, None]; H[:p, :p] += C.T @ C; h = (X * v[:, None]).sum(0); H[:p, p] += h; H[p, :p] += h; H[p, p] += v.sum(); g[:p] += X.T @ q; g[p] += q.sum()
        g, H = g / N, H / N; gr = np.r_[by - g[:p] - ridge * w[:-1], ybar - g[p]]; d = np.linalg.solve(H + np.diag(np.r_[np.full(p, ridge), 1e-9]), gr); w += d
        if np.abs(d).max() < 1e-6: break
    return w
def score(w, Af, yf, Bf):
    f = (Af @ w[:-1].astype(np.float32)).astype(np.float64); t = (Bf @ w[:-1].astype(np.float32)).astype(np.float64); f -= f.mean(); t -= t.mean(); yb = yf.mean(); k, c = 1., np.log(yb / (1 - yb)); fy = (f * yf).mean()
    for _ in range(30):
        q = 1 / (1 + np.exp(-(k * t + c))); g = np.array([fy - (q * t).mean(), yb - q.mean()]); v = q * (1 - q); H = np.array([[(v * t * t).mean(), (v * t).mean()], [(v * t).mean(), v.mean()]]); d = np.linalg.solve(H, g); k += d[0]; c += d[1]
        if np.abs(d).max() < 1e-10: break
    return k * f * yf, np.logaddexp(0, k * t + c) - c * yb
if __name__ == "__main__":
    import sys; t0 = time.time(); S7 = ("ours", "mamarin", "dimitrios", "vedant", "next2060", "yekenot", "giraffe", "samet"); A, B = np.load(R + "st/AX.npy", mmap_mode="r"), np.load(R + "st/BX.npy", mmap_mode="r"); nk, sk = json.load(open(R + "st/ax.json")); sk = np.array(sk)
    o_ = [i for i in range(len(nk)) if sk[i] in S7 and nk[i] not in DROP]; o_ = [i for i in o_ if not nk[i].startswith("tok")] + [i for i in o_ if nk[i].startswith("tok")]; A, B, nk, sk = np.asarray(A[:, o_]), np.asarray(B[:, o_]), [nk[i] for i in o_], sk[o_]; P = sum(not k.startswith("tok") for k in nk); g, gt = splits(7), np.random.default_rng(7).integers(0, 5, m); parts = [int(v) for v in sys.argv[1].split(",")]; out = []
    for k in parts:
        tr, te = g != k, g == k; Aw, yw, Bw = A[tr], y[tr], B[gt != k]; Af, yf, Bf = A[te], y[te].astype(np.float64), B[gt == k]; W = {}
        for tag, cols in (("members", slice(0, P)), ("+ tokens", slice(0, A.shape[1]))):
            X, Y = Aw[:, cols], Bw[:, cols]; pad = lambda w: np.r_[w[:-1], np.zeros(A.shape[1] - len(w) + 1), w[-1]]; w = None
            for C in (.02, 1.): w = fit_lr(X, yw, C, w); W[f"{tag} naive C={C}"] = pad(w)
            by = (X * yw[:, None]).mean(0, dtype=np.float64) - X.mean(0, dtype=np.float64) * yw.mean(); mt = Y.mean(0, dtype=np.float64); Yc = (Y - mt).astype(np.float32); by = by; v = w.copy()
            for r in (3e-5, 3e-4): v = newton(np.r_[v[:-1], np.log(yw.mean() / (1 - yw.mean()))], by, Yc, r, float(yw.mean())); W[f"{tag} aware ridge={r:.0e}"] = pad(v)
        b0 = score(W["members naive C=0.02"], Af, yf, Bf)
        for t, w in W.items(): e, h = score(w, Af, yf, Bf); de, dh = e - b0[0], h - b0[1]; out.append((k, t, (de.mean() - dh.mean()) * 1e5, np.sqrt(de.var() / len(de) + dh.var() / len(dh)) * 1e5, (auc(A @ w[:-1].astype(np.float32), te) - auc(A @ W["members naive C=0.02"][:-1].astype(np.float32), te)) * 1e5))
        print("part", k, "%.0f s" % (time.time() - t0), flush=True)
    pd.DataFrame(out, columns=["part", "stack", "test_gain", "se", "cv_auc_gain"]).to_csv(R + f"st/crossb_{parts[0]}.csv", index=False)
