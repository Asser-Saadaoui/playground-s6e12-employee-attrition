"""File 17: like file 15, plus the two public GAM-offset networks (anshumansingh001: resmlp and tabm, 5 folds with seed 42) as a family of their own. Exact fits. python u11_build.py 13|14 builds one half."""
import sys; which = sys.argv[1]; from gate13 import *; t0 = time.time()
z = np.load(D + "new_cols.npz"); zn = [str(k) for k in z["names"]]; add = [zn.index(k) for k in ("tabm", "resmlp")]; Yb = np.load(D + f"Y{which}.npy"); Y = np.hstack([Yb, z["test"][:, add]]).astype(np.float32); np.save(D + f"Y{which}n.npy", Y)
src5 = open(D + "t5_shrink.py").read().split("print(p,")[0]; src7 = open(D + "t7_nested.py").read(); src7 = src7[src7.index("fams = list("):src7.index('if __name__ == "__main__"')]
g = dict(globals()); sys.argv = ["x", which + "n"]; exec(src5, g); assert g["names"][-2:] == ["new:tabm", "new:resmlp"], g["names"][-2:]
g["fam"] = np.array([("gamnet" if v.startswith("new:") else f) for v, f in zip(g["names"], g["fam"])]); g["gap"] = (lambda a: (a.max() - a) * 1e3)(np.array([auc_(g["X"][:, j], y) for j in range(g["p"])])); exec(src7, g); X, part, fam = g["X"], g["part"], g["fam"]; assert X.shape[1] == Y.shape[1]
o = np.zeros(n); w = None
for k in range(5): cells = part[0] != k; th = g["tune"](cells, [cells & (part[0] == j) for j in range(5) if j != k], g["K"] + 1); a = fold != k; w = fit_lr(X[a], y[a], 1., w, pen=g["pen_of"](th)); o[~a] = X[~a] @ w[:-1] + w[-1]
th = g["tune"](np.ones(125, bool), [part[0] == j for j in range(5)], g["K"] + 1); w = fit_lr(X, y, 1., w, pen=g["pen_of"](th)); np.savez(D + f"f17_{which}.npz", oof=o, test=(Y @ w[:-1] + w[-1]).astype(np.float64), w=w)
print(f"{which}: exact nested CV {fauc(o).mean():.6f} | weight by family", {str(f): round(float(w[:-1][fam == f].sum()), 3) for f in g["fams"]}, f"[{time.time() - t0:.0f} s]", flush=True)
