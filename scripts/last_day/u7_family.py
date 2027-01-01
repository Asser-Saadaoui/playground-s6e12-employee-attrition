"""File 13/14 style stacks with the two new networks: penalties per family (new family 'gamnet' or inside 'mlp'), nested, three splits. 65 + 2 and 125 + 2 columns. Rule as before: at least +1 and 4 of 5 folds on our split against file 15."""
from gate13 import *; t0 = time.time(); which, extra = sys.argv[1], sys.argv[2].split(","); own_family = "own" in sys.argv[3:]
Xb = np.load(D + f"X{which}.npy"); nb = json.load(open(D + f"X{which}.json")); z = np.load(D + "new_cols.npz"); zn = [str(k) for k in z["names"]]; add = [zn.index(k) for k in extra if k]
tmp = f"{which}n"; np.save(D + f"X{tmp}.npy", np.hstack([Xb, z["oof"][:, add]]).astype(np.float32)); json.dump(nb + ["new:" + zn[i] + ("" if own_family else "_mlp") for i in add], open(D + f"X{tmp}.json", "w"))
src5 = open(D + "t5_shrink.py").read().split("print(p,")[0]; src7 = open(D + "t7_nested.py").read(); src7 = src7[src7.index("fams = list("):src7.index('if __name__ == "__main__"')]
sys.argv = ["x", tmp]; exec(src5)
if own_family: fam = np.array([("gamnet" if v.startswith("new:") else f) for v, f in zip(names, fam)])
gap = (lambda a: (a.max() - a) * 1e3)(np.array([auc_(X[:, j], y) for j in range(p)])); exec(src7); out = np.zeros((3, 5)); O = np.zeros((3, n), np.float32); TH = []
for sp in range(3):
    for k in range(5): cells = part[sp] != k; th = tune(cells, [cells & (part[sp] == j) for j in range(5) if j != k], K + 1); w = sol(H[cells].sum(0), c[cells].sum(0), th); r = SP[sp] == k; O[sp, r] = X[r] @ w.astype(np.float32); out[sp, k] = auc_(O[sp, r], y[r]); TH.append(th) if sp == 0 else None
np.savez(D + f"u7_{which}_{'own' if own_family else 'mlp'}.npz", O=O, auc=out); m = np.mean(TH, 0); print(f"{which} + {extra} {'own family' if own_family else 'in mlp'}: CV {out[0].mean():.6f} | splits {out.mean(1).round(6).tolist()} | penalties {({str(g): round(float(np.exp(m[i])), 1) for i, g in enumerate(fams)})} weak {np.exp(m[K]):.2f} [{time.time() - t0:.0f} s]")
