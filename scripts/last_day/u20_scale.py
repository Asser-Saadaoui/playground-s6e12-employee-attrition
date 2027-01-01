import sys; sys.argv = sys.argv[:1] + ["62"]; from gate13 import *; from sklearn.model_selection import StratifiedKFold
X = np.asarray(X0); f10 = np.zeros(n, int)
for k, (_, b) in enumerate(StratifiedKFold(10, shuffle=True, random_state=42).split(y, y)): f10[b] = k
m10 = np.stack([X[f10 == k].astype(np.float64).mean(0) for k in range(10)]); m5 = np.stack([X[fold == k].astype(np.float64).mean(0) for k in range(5)]); a10, a5 = np.abs(m10).max(0), np.abs(m5).max(0)
by10 = a10 < 2e-4; print("columns with mean exactly 0 in each of the 10 halves: %d | only in each of the 5 folds: %d" % (by10.sum(), ((a5 < 2e-4) & ~by10).sum())); print("inside 5 folds only:", [nmX[j] for j in np.where((a5 < 2e-4) & ~by10)[0]]); print("neither:", [nmX[j] for j in np.where(~by10 & (a5 >= 2e-4))[0]]); print("largest mean of a half, typical: 10-half columns %.6f, the others %.4f" % (np.median(a10[by10]) if by10.any() else -1, np.median(a10[~by10])))
new = np.load(D + "new_cols.npz")["oof"]; print("the two new networks: largest mean of a half", [round(float(max(abs(new[f10 == k, j].mean()) for k in range(10))), 4) for j in (0, 1)])
