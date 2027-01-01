"""Is there hidden structure in the row order? (1) neighbours in id order, (2) neighbours after undoing a 70/30 split with a common seed. z = lag-1 correlation x sqrt(rows); chance gives |z| about 1, max over many tries about 4 to 5."""
import sys, os, time, numpy as np, pandas as pd; t0 = time.time(); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"
import glob; tr = pd.read_csv(glob.glob(R + "data/**/train.csv", recursive=True)[0]); te = pd.read_csv(glob.glob(R + "data/**/test.csv", recursive=True)[0]); n, m = len(tr), len(te); N = n + m; print(n, m, "ids", tr.id.iloc[[0, -1]].tolist(), te.id.iloc[[0, -1]].tolist())
F = [c for c in te.columns if c != "id"]; C = pd.concat([tr[F], te[F]], ignore_index=True); M = np.stack([(C[c] if pd.api.types.is_numeric_dtype(C[c]) else pd.Series(pd.factorize(C[c])[0])).rank().to_numpy() for c in F]).astype(np.float32); M = (M - M.mean(1, keepdims=True)) / M.std(1, keepdims=True)
y = (tr.attrition == "Yes").to_numpy().astype(np.float32); yc = (y - y.mean()) / y.std()
z = lambda v, L: float((v[:-L] * v[L:]).mean() * np.sqrt(len(v) - L))
print("id order, label: z at lags 1,2,3,4,8,16,32,64,100,128,256,512:", [round(z(yc, L), 1) for L in (1, 2, 3, 4, 8, 16, 32, 64, 100, 128, 256, 512)])
Zf = np.array([[z(M[j, :n], L) for L in (1, 2, 4, 8, 16, 32, 64, 100, 128, 256)] for j in range(len(F))]); print("id order, 27 inputs x 10 lags on train: largest |z| %.1f, mean z^2 %.2f (1 = chance)" % (np.abs(Zf).max(), (Zf ** 2).mean()))
Zt = np.array([[z(M[j, n:], L) for L in (1, 2, 4, 8, 16, 32, 64, 100, 128, 256)] for j in range(len(F))]); print("id order, test: largest |z| %.1f, mean z^2 %.2f" % (np.abs(Zt).max(), (Zt ** 2).mean()))
b = np.array_split(np.arange(n), 200); r = np.array([y[i].mean() for i in b]); print("label rate in 200 blocks of ids: spread / chance %.3f" % (r.std() / np.sqrt(y.mean() * (1 - y.mean()) / (n / 200))))
# undo the split: the row with original position p sits at place i of train or test
j4 = [F.index(c) for c in F][:6]; S = M[j4]
def score(tr_pos, te_pos):
    o = np.empty(N, np.int64); o[tr_pos] = np.arange(n); o[te_pos] = n + np.arange(m); v = S[:, o]; a = [z(v[j], 1) for j in range(len(v))]; yy = np.full(N, 0, np.float32); yy[tr_pos] = yc; return np.r_[a, (yy[:-1] * yy[1:]).sum() / np.sqrt(((yy[:-1] != 0) & (yy[1:] != 0)).sum())]
seeds = [int(v) for v in sys.argv[1].split("-")]; best = []
for s in range(seeds[0], seeds[1]):
    p = np.random.RandomState(s).permutation(N)
    for tag, (a, b_) in {"train_test_split": (p[m:m + n], p[:m]), "sample/first part train": (p[:n], p[n:]), "first part train, rest sorted": (p[:n], np.sort(p[n:])), "sorted parts (tts)": (np.sort(p[m:]), np.sort(p[:m]))}.items(): q = score(a, b_); best.append((np.abs(q).max(), (q ** 2).mean(), s, tag))
best.sort(reverse=True); print(f"seeds {seeds}: {len(best)} tries, three largest |z|:", [(round(b[0], 1), round(b[1], 1), b[2], b[3]) for b in best[:3]], "%.0f s" % (time.time() - t0), flush=True)
