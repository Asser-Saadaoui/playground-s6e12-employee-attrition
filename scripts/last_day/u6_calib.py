"""Calibration of the +0.031.
A) Base without our three reader columns: how strongly does the honest mean of 19 GPT-2 readers (real gain +4 to +5 there) agree with labels of the scored fold? The same for the new networks on the same base.
B) The five fold models of the new TabM on the TEST rows: model k never saw fold k, if it is honest. Correction learned from fold j against (model k minus the mean of the five): diagonal (j = k) must be clearly below the rest. The same for our DistilGPT-2, which we trained ourselves."""
from gate13 import *; import pandas as pd; t0 = time.time()
tr, te = [pd.read_csv([os.path.join(r, x) for r, _, fs in os.walk(R + "data") for x in fs if x == f][0]) for f in ("train.csv", "test.csv")]; both = pd.concat([tr, te], ignore_index=True); Z = []
for c in [c for c in te if c != "id"]: v = both[c] if both[c].nunique() <= 60 else pd.qcut(both[c], 40, labels=False, duplicates="drop"); Z.append(pd.get_dummies(v.astype(str), dtype=np.float32).to_numpy())
Z = np.hstack(Z); Z = Z[:, Z[:n].sum(0) > 300]; ZT, Z = Z[n:], Z[:n]; I = np.eye(Z.shape[1]) * 60; ch = np.random.default_rng(1).integers(0, 5, n)
new = np.load(D + "new_cols.npz"); X = np.asarray(X0); nd = {str(k): new["oof"][:, i] for i, k in enumerate(new["names"])}
def fits(P):
    p = 1 / (1 + np.exp(-P)); q = p * (1 - p); e = y - p; S = {}
    for k in range(5):
        for c in range(5): r = np.where((fold == k) & (ch == c))[0]; v = Z[r]; S[k, c] = ((v * q[r][:, None]).T @ v, v.T @ e[r])
    return q, S
def corrections(q, S):
    rin, one = np.zeros(n, np.float32), np.zeros(n, np.float32)
    for c in range(5):
        B_ = {k: np.linalg.solve(sum(S[k, d][0] for d in range(5) if d != c) + I, sum(S[k, d][1] for d in range(5) if d != c)).astype(np.float32) for k in range(5)}
        for k in range(5): r = np.where((fold == k) & (ch == c))[0]; rin[r] = Z[r] @ B_[k]; one[r] = np.mean([Z[r] @ B_[j] for j in range(5) if j != k], 0)
    return rin, one
def agree(v, base, q, rin, one):
    G = np.hstack([base, np.ones((n, 1), np.float32)]).astype(np.float64); w = np.linalg.solve((G * q[:, None]).T @ G + np.eye(G.shape[1]) * 1e-3, (G * q[:, None]).T @ np.asarray(v, np.float64)); u = v - G @ w; s = np.sqrt((q * u ** 2).sum()); return [(q * u * a).sum() / s / np.sqrt((q * a ** 2).sum()) for a in (rin, one)]
def nested(XX, C=.01):
    o, w = np.zeros(n), None
    for k in range(5): a = fold != k; w = fit_lr(XX[a], y[a], C, w); o[~a] = XX[~a] @ w[:-1] + w[-1]
    return o
base = X[:, :62]; P = nested(base); q, S = fits(P); rin, one = corrections(q, S); f0 = fauc(P); print("A) base = 62 models without our readers, CV %.6f [%.0f s]" % (f0.mean(), time.time() - t0), flush=True)
for nm, v in {"gpt2_bag19 (honest)": X[:, 63], "small28 (honest)": X[:, 64], "reader3 (honest)": X[:, 62], **nd}.items():
    o = nested(np.hstack([base, np.asarray(v, np.float32)[:, None]])); a = agree(v, base, q, rin, one); print(f"   {nm:<22} gain {(fauc(o) - f0).mean() * 1e5:+.2f} | agreement with labels of the scored fold {a[0]:+.4f} | of the other folds {a[1]:+.4f}", flush=True)
P13 = np.load(D + "P13.npy"); q, S = fits(P13); BT = [np.linalg.solve(sum(S[j, c][0] for c in range(5)) + I, sum(S[j, c][1] for c in range(5))).astype(np.float32) for j in range(5)]; RT = np.stack([ZT @ b for b in BT]).astype(np.float64); RT -= RT.mean(0)   # what is special about each fold's labels, seen on the test rows
pt = 1 / (1 + np.exp(-np.load(D + "f15.npz")["test"])); qt = pt * (1 - pt); print("B) rows: fold model k, columns: labels of fold j")
def matrix(T, tag):
    T = T.astype(np.float64); T = (T - T.mean(1, keepdims=True)) / T.std(1, keepdims=True); V = T - T.mean(0); M = np.array([[(qt * V[k] * RT[j]).sum() / np.sqrt((qt * V[k] ** 2).sum() * (qt * RT[j] ** 2).sum()) for j in range(5)] for k in range(5)]); off = M[~np.eye(5, dtype=bool)]; print(f"   {tag}: own fold {np.diag(M).round(3).tolist()} mean {np.diag(M).mean():+.4f} | other folds mean {off.mean():+.4f} (sd {off.std():.3f}) | size of the differences between fold models {np.sqrt((V ** 2).mean()):.4f}", flush=True)
matrix(lo(np.load(R + "bank_new/anshuman383/r383/383_clean_gam_offset_tabm_k16_3s_test_folds.npy")), "new TabM   "); z = np.load(R + "gpt2b/out/distil_gpt2.npz"); matrix(np.stack([z[f"test_{k}"] for k in range(5)]), "DistilGPT-2")
print("%.0f s" % (time.time() - t0))
