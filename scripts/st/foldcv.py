"""Stack CV on whole base folds: weights from 4 folds, scored on the fold whose models never met them. Also the old random split, for comparison."""
from expect import *
def fcv(X, C, g=None):
    g = fold if g is None else g; f, w = [], None
    for k in range(5): a = g != k; w = fit_lr(X[a], y[a], C, w); o = np.zeros(n); o[~a] = X[~a] @ w[:-1]; f.append(auc(o, ~a))
    return np.array(f)
if __name__ == "__main__":
    import sys; t0 = time.time(); A = np.load(R + "st/AX.npy", mmap_mode="r"); nk, sk = json.load(open(R + "st/ax.json")); sk = np.array(sk); g7 = splits(7); pick = lambda *s: [i for i in range(len(nk)) if sk[i] in s and not nk[i].startswith("tok") and nk[i] not in DROP]; TK = [i for i, x in enumerate(nk) if x.startswith("tok")]
    b46 = pick("ours", "mamarin", "dimitrios", "vedant"); b57 = b46 + pick("next2060", "yekenot"); b71 = b57 + pick("samet"); kk = [i for i in pick("giraffe") if "_k34_" in nk[i] or "_k52_" in nk[i]]; b105 = b71 + pick("giraffe")
    SETS = {"46": b46, "46 + next2060, yekenot": b57, "+ samet": b71, "+ k34, k52": b71 + kk, "+ all giraffe": b105, "+ tokens": b105 + TK, "+ jinusun, goodpjw": b105 + pick("jinusun", "goodpjw2008")}; want = [int(v) for v in sys.argv[1].split(",")]; keys = list(SETS)
    for j in want:
        X = np.asarray(A[:, SETS[keys[j]]]); r = [fcv(X, .1), fcv(X, .1, g7)]; np.save(R + f"st/fcv_{j}.npy", np.array(r)); print(j, keys[j], X.shape[1], [round(v.mean(), 6) for v in r], "%.0f s" % (time.time() - t0), flush=True)
