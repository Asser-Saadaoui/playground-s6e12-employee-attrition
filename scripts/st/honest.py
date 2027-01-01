"""Real or borrowed? Within one of the 10 parts every member's model is fixed and has seen no label of the part.
S = n * (gain in log-likelihood x 2) that adding columns T to columns A can bring.
 within: from products of rows of the SAME part  -> unbiased, zero for training noise
 across: from products of rows of DIFFERENT parts -> what nested CV rewards; also counts training noise"""
from fast import *
from leak4 import f10
pf = R + "st/honest.npz"
if not os.path.exists(pf):
    X = np.load(R + "st/X.npy", mmap_mode="r"); NM = np.load(R + "st/suff.npz")["names"]; P = 148
    A = np.asarray(X[:, :P]); w = fit_lr(A, y, 1.); z0 = (A @ w[:-1] + w[-1]).astype(np.float64); del A
    q = 1 / (1 + np.exp(-z0)); s = q * (1 - q); r = y - q; K = X.shape[1] + 1; H, N, b = np.zeros((10, K, K)), np.zeros((10, K, K)), np.zeros((10, K))
    for k in range(10):
        i = np.where(f10 == k)[0]; B = np.hstack([X[i], np.ones((len(i), 1), np.float32)]).astype(np.float64); H[k] = (B * s[i, None]).T @ B; N[k] = (B * r[i, None] ** 2).T @ B; b[k] = B.T @ (s[i] * z0[i] + r[i])
    np.savez(pf, H=H, N=N, b=b, names=NM)
_h = np.load(pf); H, N, b, NM = _h["H"], _h["N"], _h["b"], list(_h["names"]); SRC = np.array([x.split(":")[0] for x in NM]); C1 = H.shape[1] - 1
def evidence(A, T):
    A = np.r_[np.asarray(A, int), C1]; T = np.asarray(T, int); HT = H.sum(0); eps = 1e-3 * np.diag(np.diag(HT)[A]) * 1e-3
    Bm = np.linalg.solve(HT[np.ix_(A, A)] + eps, HT[np.ix_(A, T)]); w = np.linalg.solve(HT[np.ix_(A, A)] + eps, b.sum(0)[A]); M = np.zeros((H.shape[1], len(T))); M[A] = -Bm; M[T, np.arange(len(T))] += 1
    HTT = M.T @ HT @ M; e, V = np.linalg.eigh((HTT + HTT.T) / 2); ok = e > 1.0; Q = V[:, ok] / np.sqrt(e[ok]); M = M @ Q; p = ok.sum()          # whitened new directions
    c = np.stack([M.T @ (b[k] - H[k][:, A] @ w) for k in range(10)]); own = np.array([np.trace(M.T @ N[k] @ M) for k in range(10)])
    within = (c ** 2).sum() - own.sum(); tot = c.sum(0); across = (tot ** 2).sum() - (c ** 2).sum()
    return p, 10 * within, np.sqrt(20 * p), across * 10 / 9, np.sqrt(2 * p), c
def show(tag, A, T):
    p, w, sw, a, sa, _ = evidence(A, T); print(f"{tag:<46} p {p:>3} | within {w:>7.0f} ± {sw:<4.0f} (z {w / sw:>5.1f}) | across {a:>7.0f} ± {sa:<3.0f} | in 1e-5 nats per row: within {w / 2 / n * 1e5:>5.1f} ± {sw / 2 / n * 1e5:.1f}, across {a / 2 / n * 1e5:>5.1f}", flush=True)
if __name__ == "__main__":
    M = [i for i in range(148)]; g = lambda *s: [i for i in M if SRC[i] in s]; base46 = g("ours", "mamarin", "dimitrios", "vedant"); TK, TE = list(np.where(SRC == "tok")[0]), list(np.where(SRC == "te")[0]); kk = [i for i in M if "_k34_" in NM[i] or "_k52_" in NM[i]]
    show("tokens given 148", M, TK); show("rates given 148", M, TE); show("next2060 + yekenot given 46", base46, g("next2060", "yekenot")); b71 = base46 + g("next2060", "yekenot", "samet"); show("samet given 57", base46 + g("next2060", "yekenot"), g("samet")); show("k34, k52 given 71", b71, kk); show("other giraffe given 71 + k34, k52", b71 + kk, [i for i in g("giraffe") if i not in kk]); show("jinusun + goodpjw given 105", [i for i in M if SRC[i] not in ("jinusun", "goodpjw2008")], g("jinusun", "goodpjw2008"))
    show("mamarin + dimitrios + vedant given ours", g("ours"), g("mamarin", "dimitrios", "vedant")); show("vedant given ours + mamarin + dimitrios", g("ours", "mamarin", "dimitrios"), g("vedant"))
