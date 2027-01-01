"""The jump again, with our three models from their raw predictions, standardised inside the 5 folds"""
import sys; sys.argv = sys.argv[:1] + ["62"]; from gate13 import *; from sklearn.model_selection import StratifiedKFold; sys.path.insert(0, R + "st"); from wide import A, nk, T10; X = np.stack([std(X0[:, j])[0] for j in range(65)], 1); f10 = np.zeros(n, int)
for k, (_, b) in enumerate(StratifiedKFold(10, shuffle=True, random_state=42).split(y, y)): f10[b] = k
zb = np.load(R + "oof/01_baselines.npz"); OWN = {k: zb["oof_" + k].astype(np.float64).ravel() for k in ("points", "stumps", "trees")}; OWN = {k: (lo(v) if v.min() >= 0 and v.max() <= 1 else v) for k, v in OWN.items()}; W = np.stack([std(v)[0] for v in OWN.values()], 1).astype(np.float64); PO = np.column_stack([np.ones(n), W, W ** 2, W[:, 2] ** 3]); INV = [np.linalg.pinv(PO[fold == k]) for k in range(5)]; h = f10 % 2 == 0
def jump(v):
    v = np.asarray(v, np.float64); s = 0
    for k in range(5):
        r = np.where(fold == k)[0]; e = v[r] - PO[r] @ (INV[k] @ v[r]); a = h[r]
        for w in (e, e * PO[r][:, 3]): s += (w[a].mean() - w[~a].mean()) ** 2 / (w[a].var() / a.sum() + w[~a].var() / (~a).sum())
    return s
half5 = [j for j in range(65) if max(abs(np.asarray(X0[f10 == k, j], np.float64).mean()) for k in range(10)) > 2e-4]; hon = [jump(X[:, j]) for j in half5 if not nmX[j].startswith("ours:")]; print("%d members with the normal scale: median %.0f, highest %.0f | above 30: %d" % (len(hon), np.median(hon), max(hon), sum(v > 30 for v in hon))); N = R + "bank_new/anshuman375/"
a = np.load(D + "new_cols.npz"); b = np.load(D + "new_banks.npz"); new = {str(k): a["oof"][:, i] for i, k in enumerate(a["names"])} | {str(k): b["oof"][:, i] for i, k in enumerate(b["names"])} | {"Solus 16u": std(lo(np.load(N + "375v2_Track_16u_Arm1_Anchor_Plus_361v3_BlendMT_oof.npy").ravel()))[0], "Solus 22u": std(lo(np.load(N + "t22/375v2_Track_22u_Arm1_Anchor_Plus_361v3_BlendMT_oof.npy").ravel()))[0]}
j = {k: jump(v) for k, v in new.items()}; print("new files:", ", ".join(f"{k.split(':')[-1]} {v:.0f}" for k, v in j.items()))
print("real 10-fold files, stored scale by halves (cannot show a jump of the average): ", {nk[i].split(":")[1]: round(jump(np.asarray(A[:, i]))) for i in range(len(nk)) if nk[i] in T10})
