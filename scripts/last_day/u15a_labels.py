"""Label test for all new files: z of the halves (honest about -3 to 3, files made on 10 folds 20 to 79) and the jump"""
import sys; sys.argv = sys.argv[:1] + ["62"]; from gate13 import *; from u15_files import files; from sklearn.model_selection import StratifiedKFold; t0 = time.time(); X = np.asarray(X0); P13 = np.load(D + "P13.npy"); p = 1 / (1 + np.exp(-P13)); q = p * (1 - p); ab, fo = np.load(D + "corr_ab.npz"), np.load(D + "corr_fold.npz"); G = np.hstack([X, np.ones((n, 1), np.float32)]).astype(np.float64); HH = (G * q[:, None]).T @ G + np.eye(66) * 1e-3; dr = (ab["rb"] - ab["ra"]).astype(np.float64); f10 = np.zeros(n, int)
for k, (_, b) in enumerate(StratifiedKFold(10, shuffle=True, random_state=42).split(y, y)): f10[b] = k
OW = X[:, [nmX.index("ours:" + k) for k in ("points", "stumps", "trees")]].astype(np.float64); PO = np.column_stack([np.ones(n), OW, OW ** 2, OW[:, 2] ** 3]); INV = [np.linalg.pinv(PO[fold == k]) for k in range(5)]
print(f"{'':<38}alone    halves z   jump   agreement with the scored fold")
for nm, (a, b) in files(R).items():
    o = np.load(a, allow_pickle=False).ravel().astype(np.float64); assert len(o) == n and np.isfinite(o).all(), nm; o = lo(o) if o.min() >= 0 and o.max() <= 1 else o; v = std(o)[0].astype(np.float64); u = v - G @ np.linalg.solve(HH, (G * q[:, None]).T @ v); t = q * u * dr; s = 0
    for k in range(5):
        r = np.where(fold == k)[0]; e = v[r] - PO[r] @ (INV[k] @ v[r]); h = f10[r] % 2 == 0
        for w in (e, e * PO[r][:, 3]): s += (w[h].mean() - w[~h].mean()) ** 2 / (w[h].var() / h.sum() + w[~h].var() / (~h).sum())
    print(f"{nm:<38}{fauc(o).mean():.5f} {t.sum() / np.sqrt((t ** 2).sum()):8.1f} {s:7.0f}   {(q * u * fo['rin']).sum() / np.sqrt((q * u ** 2).sum() * (q * fo['rin'] ** 2).sum()):+.4f}", flush=True)
print("%.0f s" % (time.time() - t0))
