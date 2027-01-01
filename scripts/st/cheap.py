"""Free ideas on top of file 13 (62 + third reader + readers' mean + small networks). python cheap.py a|b|c"""
import sys; sys.argv, W = sys.argv[:1] + ["62"], sys.argv[1]; from tpu import *
r3 = two(z["oof"].astype(np.float64), np.stack([z[f"test_{k}"] for k in range(5)]).astype(np.float64).mean(0)); b, s = bag(), small()
col = lambda v: np.asarray(v, np.float32).reshape(n, -1)
X0 = np.hstack([np.asarray(A[:, B62]), col(r3[0]), col(b[0]), col(s[0])])
def run(X, C=.01):
    w = None; o = np.zeros(n)
    for k in range(5): a = fold != k; w = fit_lr(X[a], y[a], C, w); o[~a] = X[~a] @ w[:-1] + w[-1]
    return o
f = lambda o: np.array([auc(o, fold == k) for k in range(5)])
o0 = run(X0); base = f(o0); print("file 13: %.6f" % base.mean(), flush=True)
def show(t, o): d = (f(o) - base) * 1e5; print(f"{t:<52} {d.mean():+.2f} {int((d > 0).sum())}/5 {d.round(1).tolist()}", flush=True)
if W == "a":
    sd = GO.std(0); show("+ disagreement of the readers, alone and x mean", run(np.hstack([X0, col(two(sd)[0]), col(two(sd)[0]) * col(b[0])])))
    show("+ mean squared and cubed", run(np.hstack([X0, col(b[0]) ** 2, col(b[0]) ** 3])))
    show("+ median of the readers", run(np.hstack([X0, col(two(np.median(GO, 0))[0])])))
if W == "b":
    show("all 19 readers as separate columns", run(np.hstack([X0] + [col(two(v)[0]) for v in GO])))
    for C in (.003, .03): show(f"penalty C = {C}", run(X0, C))
if W == "c":
    e = np.load(R + "seq/out1/gpt2_by_column.npz")["oof"].astype(np.float32); show("+ evidence of each of the 27 columns (GPT-2)", run(np.hstack([X0, (e - e.mean(0)) / (e.std(0) + 1e-6)])))
    rk = lambda v: v / v.std(); X1 = np.hstack([np.asarray(A[:, WIDE]), col(r3[0]), col(b[0]), col(s[0])]); o1 = run(X1, .003); show("file 14", o1); show("mean of files 13 and 14", rk(o0) + rk(o1))
