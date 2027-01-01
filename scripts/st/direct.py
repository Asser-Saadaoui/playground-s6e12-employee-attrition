"""Expected log-likelihood on the test rows, measured directly:  L(w) = mean_train[(w x) y] + c mean(y) - mean_test[log(1 + exp(w x + c))],  best scale and constant for each w.
Only needs: same rows distribution, test columns = mean of fold models, same scale. Error from a paired bootstrap over blocks."""
from expect import *
class Direct:
    def __init__(s, A, B, blocks=100):
        s.A, s.B, s.yb = A, B, float(y.mean()); r = np.random.default_rng(0); s.ga, s.gb = r.integers(0, blocks, n), r.integers(0, blocks, m); s.K = blocks
    def parts(s, w):
        f = s.A @ w.astype(np.float32); t = s.B @ w.astype(np.float32); f, t = f.astype(np.float64), t.astype(np.float64); f -= f.mean(); t -= t.mean(); k, c = 1., np.log(s.yb / (1 - s.yb)); fy = (f * y).mean()
        for _ in range(30):                                                            # best scale k and constant c on the test side
            p = 1 / (1 + np.exp(-(k * t + c))); g = np.array([fy - (p * t).mean(), s.yb - p.mean()]); v = p * (1 - p); H = np.array([[(v * t * t).mean(), (v * t).mean()], [(v * t).mean(), v.mean()]]); d = np.linalg.solve(H, g); k += d[0]; c += d[1]
            if np.abs(d).max() < 1e-10: break
        e = k * f * y; h = np.logaddexp(0, k * t + c) - c * s.yb; return e, h, k
    def gain(s, w, base):
        e, h, k = s.parts(w); G = (e.mean() - h.mean() - (base[0].mean() - base[1].mean())) * 1e5; de, dh = (e - base[0]) - (e - base[0]).mean(), (h - base[1]) - (h - base[1]).mean(); return G, np.sqrt(de.var() / n + dh.var() / m) * 1e5, k
if __name__ == "__main__":
    t0 = time.time(); S7 = ("ours", "mamarin", "dimitrios", "vedant", "next2060", "yekenot", "giraffe", "samet"); A, B, nk, sk = load(S7, tokens=True); P = sum(not k.startswith("tok") for k in nk)
    M = Direct(A, B); pad = lambda w: np.r_[w[:-1], np.zeros(A.shape[1] - len(w) + 1)]; w0 = pad(fit_lr(A[:, :P], y, .02)); b0 = M.parts(w0); print("scale that the base stack needs on test: %.4f" % b0[2])
    W = {"members C=0.1": pad(fit_lr(A[:, :P], y, .1)), "members C=1": pad(fit_lr(A[:, :P], y, 1.)), "members C=0.005": pad(fit_lr(A[:, :P], y, .005)), "tokens C=0.1": fit_lr(A, y, .1)[:-1], "tokens C=1": fit_lr(A, y, 1.)[:-1], "tokens C=10": fit_lr(A, y, 10.)[:-1]}
    np.savez(R + "st/direct_w.npz", base=w0, **{k.replace(" ", "_").replace("=", ""): v for k, v in W.items()})
    for k, w in W.items(): G, se, sc = M.gain(w, b0); f, t = A @ (w - w0).astype(np.float32), B @ (w - w0).astype(np.float32); print(f"{k:<18} measured gain on test {G:7.2f} ± {se:.2f} | sd of the change: train {f.std():.4f} test {t.std():.4f}", "%.0f s" % (time.time() - t0), flush=True)
