"""Shared base for the last day: the 65 columns of file 13, saved once and read as memory maps. python base13.py  -> writes X13.npy, Y13.npy, P13.npy"""
import sys, time, os; t0 = time.time(); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../st")); sys.argv = sys.argv[:1] + ["62"]
from tpu import *
if __name__ == "__main__":
    r3 = two(z["oof"].astype(np.float64), np.stack([z[f"test_{k}"] for k in range(5)]).astype(np.float64).mean(0)); L = [r3, bag(), small()]
    X = np.hstack([np.asarray(A[:, B62])] + [c[0][:, None] for c in L]).astype(np.float32); Y = np.hstack([np.asarray(B[:, B62])] + [c[1][:, None] for c in L]).astype(np.float32)
    np.save(R + "last_day/X13.npy", X); np.save(R + "last_day/Y13.npy", Y); np.save(R + "last_day/yf.npy", np.stack([y, fold]).astype(np.int8)); print(X.shape, Y.shape, "%.0f s" % (time.time() - t0), flush=True)
    t1 = time.time(); w = None; o = np.zeros(n)
    for k in range(5): a = fold != k; w = fit_lr(X[a], y[a], .01, w); o[~a] = X[~a] @ w[:-1] + w[-1]
    f = [auc(o, fold == k) for k in range(5)]; print("file 13 CV %.6f" % np.mean(f), np.round(f, 6), "five fits %.0f s" % (time.time() - t1)); np.save(R + "last_day/P13.npy", o); json.dump([nk[i] for i in B62] + ["reader3", "gpt2_bag19", "small28"], open(R + "last_day/X13.json", "w"))
