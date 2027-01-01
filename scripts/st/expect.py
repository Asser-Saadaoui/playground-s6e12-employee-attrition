"""Expected gain on the TEST rows for any weights. b = E[x y] from the labelled rows (same for one fold model and for the mean of the fold models),
Sigma_test measured on the test rows, u = noise the stack shares with each member (from the train/test difference of disagreements between sources)."""
from corr import *
names = json.load(open(R + "st/names.json")); srcA = blocks_of(names); DROP = ("next2060:realmlp", "next2060:glmboost", "giraffe:giraffe_recgen_mean", "giraffe:giraffe_halnet_v2", "next2060:gentf_fixed_bag4")
def load(sources, tokens=False, drop=DROP):
    keep = [i for i in range(len(names)) if srcA[i] in sources and names[i] not in drop]; A, B = np.asarray(np.load(R + "st/O2.npy", mmap_mode="r"))[:, keep], np.asarray(np.load(R + "st/T2.npy", mmap_mode="r"))[:, keep]; nk, sk = [names[i] for i in keep], list(srcA[keep])
    if tokens:
        from leak4 import f10
        b = R + "bank/sametsssx_s6e12-oof-bank-glmboost-token-te/fo10_tokllr_"; L, LT = np.load(b + "oof.npy").astype(np.float32), np.load(b + "test.npy").astype(np.float32); mu = np.stack([L[f10 == k].mean(0) for k in range(10)]); sd = np.stack([L[f10 == k].std(0) for k in range(10)])
        A = np.hstack([A, (L - mu[f10]) / sd[f10]]).astype(np.float32); B = np.hstack([B, (LT - mu.mean(0)) / sd.mean(0)]).astype(np.float32); nk += [f"tok:{j}" for j in range(39)]; sk += ["samet"] * 39
    return A, B, nk, np.array(sk)
class Exp:
    def __init__(s, A, B, sk, wa, ca):
        """wa: base weights (zeros allowed for columns outside the base)"""
        s.A, s.B, s.wa = A, B, wa; z, zt = A @ wa + ca, B @ wa + ca; q, qt = 1 / (1 + np.exp(-z)), 1 / (1 + np.exp(-zt)); st, sw = qt * (1 - qt), q * (1 - q); s.sm = sw.mean()
        _, inf = noise(A.astype(np.float64), B.astype(np.float64), wa, sk, sw, st); s.u = inf["u"]; s.v = wa @ inf["u"]; s.inf = inf
        SS = st.sum(); mu = (B.astype(np.float64) * st[:, None]).sum(0) / SS; zc = zt - (st * zt).sum() / SS; s.Z = (st * zc ** 2).sum() / SS; s.bt = ((B - mu) * (st * zc)[:, None]).sum(0) / SS / s.Z; D = B - mu - np.outer(zc, s.bt); s.D = (D * st[:, None]).T @ D / SS
        AA = A.astype(np.float64); s.rho = ((AA - (AA * sw[:, None]).sum(0) / sw.sum()) * (y - q)[:, None]).sum(0) / n / s.sm                      # gradient of the labels, in the same units
        s.b = s.bt * s.Z + s.u + s.rho; s.J0 = s.J(wa)
    def J(s, w): k = s.bt @ w; return .5 * (s.b @ w) ** 2 / (k * k * s.Z + w @ s.D @ w)
    def gain(s, w): return (s.J(w) - s.J0) * s.sm * 1e5                                            # 1e-5 nats per row
    def best(s, lam, pen=None):
        """weights with the largest expected gain, shrunk towards the base weights"""
        p = len(s.wa); P = np.eye(p) - np.outer(s.wa, s.bt); g = s.u + s.rho; g = g - s.bt * (s.wa @ g); dl = np.linalg.solve(s.D + np.diag(np.full(p, lam) if pen is None else pen), g); return s.wa * (1 - s.bt @ dl) + dl
if __name__ == "__main__":
    t0 = time.time(); S7 = ("ours", "mamarin", "dimitrios", "vedant", "next2060", "yekenot", "giraffe", "samet"); A, B, nk, sk = load(S7, tokens=True); P = sum(not k.startswith("tok") for k in nk); print(P, "members + 39 tokens")
    wf = fit_lr(A[:, :P], y, .02); wa = np.r_[wf[:-1], np.zeros(39)]; E = Exp(A, B, sk, wa, wf[-1]); print("noise sd of the stack %.4f; expected test gain from less noise alone %.1f (1e-5 nats)" % (np.sqrt(max(E.v, 0)), .5 * E.v * E.sm * 1e5))
    w1 = fit_lr(A[:, :P], y, 1.); print("members only: C=1 fit on train -> expected on test %.2f" % E.gain(np.r_[w1[:-1], np.zeros(39)]))
    for C in (.1, 1., 10.): w = fit_lr(A, y, C); print(f"with tokens, plain fit C={C}: expected on test {E.gain(w[:-1]):.2f}", "%.0f s" % (time.time() - t0), flush=True)
    for lam in (1e-5, 1e-4, 1e-3): pen = np.full(P + 39, lam); pen[P:] = 1e6; print(f"corrected, ridge {lam:.0e}: members only {E.gain(E.best(lam, pen)):.2f} | with tokens {E.gain(E.best(lam)):.2f}")
