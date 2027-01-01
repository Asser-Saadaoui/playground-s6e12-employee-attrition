from fast import *
_s = np.load(R + "st/suff.npz"); HB, cB, g20, NM = _s["H"], _s["c"], _s["g"], list(_s["names"]); X = np.load(R + "st/X.npy", mmap_mode="r"); BL = [np.where(g20 == k)[0] for k in range(20)]; XB = [np.asarray(X[i]) for i in BL]; YBL = [YB[i] for i in BL]
def centred(blocks, cols):
    j = np.r_[cols, HB.shape[1] - 1]; H, c = HB[blocks].sum(0)[np.ix_(j, j)], cB[blocks].sum(0)[j]; a = H[:-1, -1] / H[-1, -1]
    return H[:-1, :-1] - np.outer(a, H[-1, :-1]), c[:-1] - a * c[-1]
def cv(method, cols, reps=3, base=None, show=None):
    """5-fold over the 20 blocks, repeated with other groupings. method(H, c) -> weights. Returns mean AUC per part (reps x 5)."""
    cols = np.asarray(cols); out = []
    for r in range(reps):
        o = np.random.default_rng(r).permutation(20)
        for k in range(5):
            te = o[4 * k:4 * k + 4]; tr = np.setdiff1d(o, te); w = method(*centred(tr, cols)).astype(np.float32); s = np.concatenate([XB[b][:, cols] @ w for b in te]); t = np.concatenate([YBL[b] for b in te]); i = np.argsort(s); q = t[i]; pos = q.sum(); out.append((np.nonzero(q)[0].astype(float).sum() + pos - pos * (pos + 1) / 2) / (pos * (len(q) - pos)))
    out = np.array(out).reshape(reps, 5)
    if show: d = (out - (base if base is not None else out)) * 1e5; print(f"{show:<58} {out.mean():.6f} | {d.mean():+6.2f} x1e-5 | per repeat {d.mean(1).round(2)}", flush=True)
    return out
def ridge(C, pen=None): return lambda H, c: np.linalg.solve(H + np.diag(np.full(len(c), 1 / C) * (1 if pen is None else pen)), c)
