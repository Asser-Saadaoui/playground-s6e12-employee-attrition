from corr import *
t0 = time.time(); names = json.load(open(R + "st/names.json")); src = blocks_of(names); keep = [i for i in range(148) if src[i] not in ("jinusun", "goodpjw2008")]; A, B = np.asarray(np.load(R + "st/O2.npy", mmap_mode="r"))[:, keep].astype(np.float64), np.asarray(np.load(R + "st/T2.npy", mmap_mode="r"))[:, keep].astype(np.float64); nk = [names[i] for i in keep]; sk = src[keep]; p = len(keep)
CA, CB = np.corrcoef(A.T), np.corrcoef(B.T); I, J = np.triu_indices(p, 1); g = 1 - CA[I, J]; h = 1 - CB[I, J]; o = np.argsort(g)[:14]; print("closest pairs: 1 - correlation on train and on test"); print("\n".join(f"   {nk[I[k]]:<44}{nk[J[k]]:<44}{g[k]:.6f} {h[k]:.6f}" for k in o))
q_ = np.where(h > g * 1.15)[0]; print("pairs that differ MORE on test than on train:", len(q_), [(nk[I[k]], nk[J[k]], round(g[k], 5), round(h[k], 5)) for k in q_[np.argsort(-(h / g)[q_])][:10]])
# stable part: which members have a test file that is not an average (ratio of disagreement near 1)
w = fit_lr(A.astype(np.float32), y, .02); c0 = w[-1]; w = w[:-1]; z, zt = A @ w + c0, B @ w + c0; q, qt = 1 / (1 + np.exp(-z)), 1 / (1 + np.exp(-zt)); s, st = q * (1 - q), qt * (1 - qt); sm = s.mean()
S = s.sum(); mu = (A * s[:, None]).sum(0) / S; zb = (s * z).sum() / S; be = ((A - mu) * (s * (z - zb))[:, None]).sum(0) / (s * (z - zb) ** 2).sum(); D, Dt = A - mu - np.outer(z - zb, be), B - mu - np.outer(zt - zb, be); D -= D.mean(0); Dt -= Dt.mean(0)
direct = ((D * q[:, None]).mean(0) - (Dt * qt[:, None]).mean(0)) / sm; Cn = (np.cov((D * (q - q.mean())[:, None]).T) / n + np.cov((Dt * (qt - qt.mean())[:, None]).T) / m) / sm ** 2
_, inf = noise(A, B, w, sk, s, st); u = inf["u"] - inf["be"] * (w @ inf["u"]) / (w @ inf["be"]); r = direct - u
print("\nmember: measured mismatch, model value, sampling error (1e-4)"); sd = np.sqrt(np.diag(Cn)); o = np.argsort(-np.abs(r / sd)); print("\n".join(f"   {nk[k]:<44}{direct[k] * 1e4:8.2f}{u[k] * 1e4:8.2f}{sd[k] * 1e4:8.2f}  z {r[k] / sd[k]:5.1f}" for k in o[:16]))
e, V = np.linalg.eigh(Cn); ok = e > e.max() * 1e-7; f = lambda v: ((V[:, ok].T @ v) ** 2 / e[ok]).sum(); print("chi-square with", ok.sum(), "directions: measured alone %.0f, after the model %.0f" % (f(direct), f(r)), "%.0f s" % (time.time() - t0))
np.savez(R + "st/corr4.npz", direct=direct, u=u, Cn=Cn, w=w, c0=c0, keep=np.array(keep))
