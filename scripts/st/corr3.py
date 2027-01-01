from corr import *
t0 = time.time(); names = json.load(open(R + "st/names.json")); src = blocks_of(names); keep = [i for i in range(148) if src[i] not in ("jinusun", "goodpjw2008")]; A, B = np.asarray(np.load(R + "st/O2.npy", mmap_mode="r"))[:, keep].astype(np.float64), np.asarray(np.load(R + "st/T2.npy", mmap_mode="r"))[:, keep].astype(np.float64); nk = [names[i] for i in keep]; sk = src[keep]; p = len(keep)
w = fit_lr(A.astype(np.float32), y, .02); c0 = w[-1]; w = w[:-1]; z, zt = A @ w + c0, B @ w + c0; q, qt = 1 / (1 + np.exp(-z)), 1 / (1 + np.exp(-zt)); s, st = q * (1 - q), qt * (1 - qt)
Sig, inf = noise(A, B, w, sk, s, st); fixu = lambda i, w: i["u"] - i["be"] * (w @ i["u"]) / (w @ i["be"]); u = fixu(inf, w); sm = s.mean(); print("noise sd of the stack: from u %.4f, from v %.4f" % (np.sqrt(max(w @ inf["u"], 0)), np.sqrt(max(inf["v"], 0))))
# direct measurement of the same quantity: E_train[d p(z)] - E_test[d p(zt)], d = member minus its weighted regression on the stack
def dev(X, z, s):
    S = s.sum(); mu = (X * s[:, None]).sum(0) / S; zc = z - (s * z).sum() / S; be = ((X - mu) * (s * zc)[:, None]).sum(0) / (s * zc * zc).sum(); return X - mu - np.outer(zc, be), be
D, be = dev(A, z, s); Dt, bt = dev(B, zt, st); a = (D * q[:, None]).mean(0); b_ = (Dt * qt[:, None]).mean(0); va, vb = (D * q[:, None]).var(0) / n, (Dt * qt[:, None]).var(0) / m; direct = (a - b_) / sm; se = np.sqrt(va + vb) / sm
print("direct against model: correlation %.3f, slope %.2f | size of the direct value %.2e, its sampling error %.2e, size of the model value %.2e" % (np.corrcoef(direct, u)[0, 1], (direct * u).sum() / (u * u).sum(), np.sqrt((direct ** 2).mean()), np.sqrt((se ** 2).mean()), np.sqrt((u ** 2).mean())))
# split halves: how stable is u (rows split in two)?
us = []
for k in range(2):
    i, j = np.arange(n) % 2 == k, np.arange(m) % 2 == k; us.append(fixu(noise(A[i], B[j], w, sk, s[i], st[j])[1], w))
print("u from two halves of the rows: correlation %.3f, rms difference %.2e" % (np.corrcoef(*us)[0, 1], np.sqrt(((us[0] - us[1]) ** 2).mean())))
Hte = (Dt * st[:, None]).T @ Dt / m; e, V = np.linalg.eigh(Hte); g = sm * u; gv = V.T @ g
print("ridge | predicted gain on test, 1e-5 nats | change sd on test | noise cost if u has error 3e-5 / 1e-4 per member")
for lam in (0, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4):
    dl = gv / (e + lam); ok = e > 1e-12; gain = (gv * dl - .5 * e * dl ** 2)[ok].sum(); cost = [(.5 * e / (e + lam) ** 2 * (sm * r) ** 2)[ok].sum() for r in (3e-5, 1e-4)]; d = V @ dl; print(f"{lam:.0e} | {gain * 1e5:6.2f} | {(Dt @ d).std():.4f} | {cost[0] * 1e5:.2f} / {cost[1] * 1e5:.2f}")
np.savez(R + "st/corr3.npz", u=u, w=w, c0=c0, keep=np.array(keep), Hte=Hte, sm=sm, direct=direct, se=se); lam = 1e-5; d = V @ (gv / (e + lam)); o = np.argsort(-np.abs(d)); print([(nk[i][:32], round(w[i], 2), round(d[i], 2)) for i in o[:14]]); print("change per source:", {k: round(d[sk == k].sum(), 2) for k in dict.fromkeys(sk)}, "%.0f s" % (time.time() - t0))
print("\n--- check with one common transformation (train regression used for both) ---")
S = s.sum(); mu = (A * s[:, None]).sum(0) / S; zb = (s * z).sum() / S; Dc = B - mu - np.outer(zt - zb, be)            # test deviations with the TRAIN mean and slope
a = (D * q[:, None]).mean(0); b_ = (Dc * qt[:, None]).mean(0); direct = (a - b_) / sm
print("all members: correlation direct / model %.3f, slope %.2f" % (np.corrcoef(direct, u)[0, 1], (direct * u).sum() / (u * u).sum()))
for lam in (1e-5, 1e-4, 1e-3):
    dl = V @ (gv / (e + lam)); f, ft = D @ dl, Dc @ dl; val = (f * q).mean() - (ft * qt).mean(); se1 = np.sqrt((f * q).var() / n + (ft * qt).var() / m); mean_d = f.mean() - ft.mean(); se0 = np.sqrt(f.var() / n + ft.var() / m)
    # remove the shift of the plain mean (a constant does not change the ranking)
    val2 = ((f - f.mean()) * q).mean() - ((ft - ft.mean()) * qt).mean(); pred = float(g @ dl); print(f"ridge {lam:.0e}: predicted {pred * 1e5:.2f}, measured {val * 1e5:.2f} (mean removed {val2 * 1e5:.2f}) ± {se1 * 1e5:.2f}   [1e-5 units] | sd of the direction train {f.std():.4f} test {ft.std():.4f}")
