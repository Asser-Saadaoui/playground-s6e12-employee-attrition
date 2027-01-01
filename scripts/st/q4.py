from honest import *
t0 = time.time(); TK = list(np.where(SRC == "tok")[0]); M = list(range(148)); cn = pd.read_csv(R + "bank/sametsssx_s6e12-oof-bank-glmboost-token-te/fo10_tokllr_columns.csv", header=None)[0].tolist()[1:]
X = np.load(R + "st/X.npy", mmap_mode="r"); T = np.load(R + "st/T.npy", mmap_mode="r"); B = R + "bank/sametsssx_s6e12-oof-bank-glmboost-token-te/fo10_tokllr_"; L, LT = np.load(B + "oof.npy").astype(np.float32), np.load(B + "test.npy").astype(np.float32); LTs = (LT - L.mean(0)) / (L.std(0) + 1e-6)
def solve(cols, C):
    A = np.r_[cols, C1]; HT = H.sum(0)[np.ix_(A, A)] + np.diag(np.r_[np.full(len(cols), 1 / C), 0]); return np.linalg.solve(HT, b.sum(0)[A])
w1, w2 = solve(M, 10.), solve(M + TK, 10.)
a = np.asarray(X[:, :148]) @ w1[:-1] + w1[-1]; c = np.asarray(X[:, :148]) @ w2[:148] + np.asarray(X[:, TK]) @ w2[148:-1] + w2[-1]; at = np.asarray(T) @ w1[:-1] + w1[-1]; ct = np.asarray(T) @ w2[:148] + LTs @ w2[148:-1] + w2[-1]
d, dt = c - a, ct - at; print("change in log-odds: train sd %.4f mean %.4f | test sd %.4f mean %.4f" % (d.std(), d.mean(), dt.std(), dt.mean())); print("quantiles of the change, train", np.quantile(d, [0, .001, .01, .1, .5, .9, .99, .999, 1]).round(3), "\n                          test ", np.quantile(dt, [0, .001, .01, .1, .5, .9, .99, .999, 1]).round(3))
print("score spread: train", a.std().round(4), c.std().round(4), "test", at.std().round(4), ct.std().round(4))
raw = w2[148:-1] / (L.std(0) + 1e-6); ref = None
print("weight on the raw evidence of each token (a plain sum would give one common number):"); print({cn[j]: round(float(raw[j]), 3) for j in np.argsort(-np.abs(w2[148:-1]))[:39]}); print("sd of raw evidence:", {cn[j]: round(float(L[:, j].std()), 3) for j in range(39)})
p = 1 / (1 + np.exp(-a)); q = 1 / (1 + np.exp(-c)); gain = np.where(YB, np.log(q / p), np.log((1 - q) / (1 - p))); o = np.argsort(-np.abs(d)); print("total gain in nats", gain.sum().round(1), "| share from rows with the largest change: 0.1%%: %.1f, 1%%: %.1f, 10%%: %.1f, 50%%: %.1f" % tuple(gain[o[:int(n * f)]].sum() for f in (.001, .01, .1, .5))); print("%.0f s" % (time.time() - t0))
