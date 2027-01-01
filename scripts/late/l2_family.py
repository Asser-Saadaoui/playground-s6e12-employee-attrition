"""File 17 again with 51 readers: one penalty per family, chosen inside the training folds, three splits, against file 17 itself; then the exact fits. python l2_family.py 13|14 builds one half (67 or 127 columns)."""
import sys, os; which = sys.argv[1]; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../last_day"))
from gate13 import *; t0 = time.time(); src5 = open(D + "t5_shrink.py").read().split("print(p,")[0]; src7 = open(D + "t7_nested.py").read(); src7 = src7[src7.index("fams = list("):src7.index('if __name__ == "__main__"')]
g = dict(globals()); sys.argv = ["x", which + "r"]; exec(src5, g); assert g["names"][-2:] == ["new:tabm", "new:resmlp"] and "gpt2_bag51" in g["names"]
g["fam"] = np.array([("gamnet" if v.startswith("new:") else f) for v, f in zip(g["names"], g["fam"])]); g["gap"] = (lambda a: (a.max() - a) * 1e3)(np.array([auc_(g["X"][:, j], y) for j in range(g["p"])])); exec(src7, g); X, H, c, part, fam, K, SP = (g[k] for k in ("X", "H", "c", "part", "fam", "K", "SP"))
O, out = np.zeros((3, n), np.float32), np.zeros((3, 5))
for sp in range(3):
    for k in range(5): cells = part[sp] != k; th = g["tune"](cells, [cells & (part[sp] == j) for j in range(5) if j != k], K + 1); w = g["sol"](H[cells].sum(0), c[cells].sum(0), th); r = SP[sp] == k; O[sp, r] = X[r] @ w.astype(np.float32); out[sp, k] = auc_(O[sp, r], y[r])
ref = np.load(D + f"u7_{which}n_own.npz")["auc"]; d = (out - ref) * 1e5; print(f"{which}: {X.shape[1]} columns, 51 readers, CV {out[0].mean():.6f}, before {ref[0].mean():.6f} | three splits", " | ".join(f"{v.mean():+.2f} {int((v > 0).sum())}/5" for v in d), f"| our split {d[0].round(1).tolist()} [{time.time() - t0:.0f} s]", flush=True)
Y = np.load(D + f"Y{which}r.npy"); o = np.zeros(n); w = None
for k in range(5): cells = part[0] != k; th = g["tune"](cells, [cells & (part[0] == j) for j in range(5) if j != k], K + 1); a = fold != k; w = fit_lr(X[a], y[a], 1., w, pen=g["pen_of"](th)); o[~a] = X[~a] @ w[:-1] + w[-1]
th = g["tune"](np.ones(125, bool), [part[0] == j for j in range(5)], K + 1); w = fit_lr(X, y, 1., w, pen=g["pen_of"](th)); np.savez(D + f"f20_{which}.npz", oof=o, test=(Y @ w[:-1] + w[-1]).astype(np.float64), w=w, O=O, auc=out)
print(f"{which}: exact nested CV {fauc(o).mean():.6f} | weight by family", {str(f): round(float(w[:-1][fam == f].sum()), 3) for f in g["fams"]}, "| weight of the readers' mean %.3f" % w[g["names"].index("gpt2_bag51")], f"[{time.time() - t0:.0f} s]", flush=True)
