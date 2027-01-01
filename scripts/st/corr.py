"""Stack weights for the TEST predictions. x_train = signal + noise of one model, x_test = signal + noise of the mean of the fold models.
Labels only enter through the train rows; the noise difference is read from the spread of the members' disagreements (train against test), no labels.
H_test = H_train - n * Sigma,  w_test = (H_test + ridge)^-1 b,  b = H_train w_train + ridge part."""
from fast import *
def blocks_of(names): return np.array([x.split(":")[0] for x in names])
def noise(A, B, w, src, s, st):
    """Sigma (p x p): covariance (weighted with s) of the noise that disappears by averaging. Noise of different sources is taken as independent."""
    z, zt = A @ w, B @ w; zc, ztc = z - (s * z).sum() / s.sum(), zt - (st * zt).sum() / st.sum()
    def dev(X, z, s):
        S = s.sum(); mu = (X * s[:, None]).sum(0) / S; be = ((X - mu) * (s * z)[:, None]).sum(0) / (s * z * z).sum(); D = (X - mu) - np.outer(z, be); return be, (D * s[:, None]).T @ D / S
    be, Dtr = dev(A, zc, s); bt, Dte = dev(B, ztc, st); De = Dtr - Dte; p = len(w)
    # De = Sig - be u' - u be' + v be be' ; other sources: Sig_ij = 0 -> solve u, v from the off-block entries
    off = src[:, None] != src[None, :]; I, J = np.where(np.triu(off, 1)); M = np.zeros((len(I), p + 1)); r = np.arange(len(I)); M[r, J] = -be[I]; M[r, I] = -be[J]; M[:, p] = be[I] * be[J]
    q = np.linalg.lstsq(M, De[I, J], rcond=None)[0]; u, v = q[:p], q[p]; Sig = De + np.outer(be, u) + np.outer(u, be) - v * np.outer(be, be); fit = np.sqrt(np.mean((M @ q - De[I, J]) ** 2))
    Sig[off] = 0; e, V = np.linalg.eigh((Sig + Sig.T) / 2); Sig = (V * np.clip(e, 0, None)) @ V.T; return Sig, dict(u=u, v=v, rest=fit, size=np.sqrt(np.mean(De[I, J] ** 2)), De=De, be=be, bt=bt)
if __name__ == "__main__":
    t0 = time.time(); names = json.load(open(R + "st/names.json")); src = blocks_of(names); keep = [i for i in range(148) if src[i] not in ("jinusun", "goodpjw2008")]; A, B = np.asarray(np.load(R + "st/O.npy", mmap_mode="r"))[:, keep], np.asarray(np.load(R + "st/T.npy", mmap_mode="r"))[:, keep]; nk = [names[i] for i in keep]; sk = src[keep]
    for C in (.02, 1.):
        wf = fit_lr(A, y, C); w, c0 = wf[:-1], wf[-1]; z, zt = A @ w + c0, B @ w + c0; q, qt = 1 / (1 + np.exp(-z)), 1 / (1 + np.exp(-zt)); s, st = q * (1 - q), qt * (1 - qt)
        Sig, inf = noise(A.astype(np.float64), B.astype(np.float64), w, sk, s, st); Hs = ((A - (A * s[:, None]).sum(0) / s.sum()) * s[:, None]).T.astype(np.float64) @ A; W = s.sum(); Ht = Hs - W * Sig; L = np.eye(len(w)) / C
        wt = np.linalg.solve(Ht + L, (Hs + L) @ w - 0 * w); d = wt - w; print(f"C {C}: off-block entries: size {inf['size']:.2e}, left after the fit {inf['rest']:.2e} | noise sd of the stack itself: {np.sqrt(max(w @ Sig @ w, 0)):.4f} (from v: {np.sqrt(max(inf['v'], 0)):.4f})")
        print("   predicted gain on test, 1e-5 nats per row: %.2f | change of the stack's log-odds on test: sd %.4f | smallest eigenvalue of H_test %.1f" % (.5 * d @ Ht @ d / n * 1e5, (B @ d).std(), np.linalg.eigvalsh(Ht).min()))
        o = np.argsort(-np.abs(d)); print("   largest changes:", [(nk[i][:34], round(w[i], 2), round(wt[i], 2)) for i in o[:10]]); print("   total weight per source:", {k: (round(w[sk == k].sum(), 2), round(wt[sk == k].sum(), 2)) for k in dict.fromkeys(sk)}); print("   noise sd by member (top):", [(nk[i][:30], round(np.sqrt(Sig[i, i]), 3)) for i in np.argsort(-np.diag(Sig))[:6]], "%.0f s" % (time.time() - t0))
