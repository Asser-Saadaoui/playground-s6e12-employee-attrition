"""New idea: stack weights that depend on the row. Extra columns next to the 65 members, each block with its own penalty, chosen inside the training folds by log-loss; the family penalties stay as they were chosen without the block.
Rule fixed before the run: at least +1 on our split with 4 of 5 folds, and a positive mean on both other splits. python u1_blocks.py <block>"""
from gate13 import *; import pandas as pd; t0 = time.time(); which, sys.argv = sys.argv[1], ["x", "13"]
src5 = open(D + "t5_shrink.py").read().split("print(p,")[0]; g = dict(globals())
src7 = open(D + "t7_nested.py").read(); src7 = src7[src7.index("fams = list("):src7.index('if __name__ == "__main__"')]
exec(src5, g); g["gap"] = (lambda a: (a.max() - a) * 1e3)(np.array([auc_(g["X"][:, j], y) for j in range(g["p"])])); exec(src7, g)
X, fam, SP, part, s0, u0, w0, p = g["X"], g["fam"], g["SP"], g["part"], g["s0"], g["u0"], g["w0"], g["p"]
cache = D + "th13.npy"
if os.path.exists(cache): TH = np.load(cache)
else: TH = np.array([[g["tune"](part[sp] != k, [(part[sp] != k) & (part[sp] == j) for j in range(5) if j != k], g["K"] + 1) for k in range(5)] for sp in range(3)]); np.save(cache, TH)
F = {f: X[:, fam == f].mean(1).astype(np.float64) for f in ("gpt2", "gen", "mlp", "tree", "lin")}; allm = np.mean(list(F.values()), 0); con = {f: F[f] - F["tree"] for f in ("gpt2", "gen", "mlp", "lin")}
tr = pd.read_csv([os.path.join(r, x) for r, _, fs in os.walk(R + "data") for x in fs if x == "train.csv"][0]); cols = [c for c in tr if c not in ("id", "attrition")]; num = [c for c in cols if tr[c].dtype.kind in "if"]; Z = tr[num].to_numpy(float); Z = (Z - Z.mean(0)) / Z.std(0); O = pd.get_dummies(tr[[c for c in cols if c not in num]].astype(str), drop_first=True).to_numpy(float); O = (O - O.mean(0)) / O.std(0); M_ = np.hstack([Z, O])
def spline(s, k=6): b = np.quantile(s, np.linspace(.03, .97, k)); return np.stack([s] + [np.maximum(s - v, 0) for v in b[1:-1]], 1)
if which in con: E = con[which][:, None] / con[which].std() * M_                      # the weight of this family depends on the raw columns
elif which == "slope": E = allm[:, None] / allm.std() * M_                              # the slope of everything depends on the raw columns
elif which == "risk": B_ = spline(allm / allm.std()); E = np.hstack([con[f][:, None] / con[f].std() * B_ for f in con] + [B_[:, 1:]])
elif which == "raw": E = np.hstack([M_, Z ** 2 - 1] + [pd.get_dummies(tr[c], dtype=float).to_numpy()[:, 1:] for c in num if tr[c].nunique() <= 60])
elif which == "col_gpt2": E = np.load(R + "seq/out1/gpt2_by_column.npz")["oof"].astype(np.float64)
elif which == "col_small": E = np.load(R + "seq/out1/small_networks_by_token.npz")["oof"].astype(np.float64)
elif which == "inside_gen": q = fam == "gen"; v = X[:, q] - X[:, q].mean(1, keepdims=True); E = np.hstack([v * (allm[:, None] / allm.std()), v * Z[:, [num.index(c) for c in num if "burnout" in c or "satisfaction" in c or "income" in c][0]][:, None]])
E = np.asarray(E, np.float64); E = E[:, E.std(0) > 1e-9]; E -= E.mean(0); E = E / (E.std(0) if not which.startswith("col") else E.std()); K = E.shape[1]
XE = np.hstack([X, E.astype(np.float32)]); P = p + K; cell = SP[0] * 25 + SP[1] * 5 + SP[2]; H, c = np.zeros((125, P, P)), np.zeros((125, P))
for j in range(125): i = np.where(cell == j)[0]; B_ = XE[i].astype(np.float64); s = s0[i]; B_ -= (B_ * s[:, None]).sum(0) / s.sum(); H[j] = (B_ * s[:, None]).T @ B_; c[j] = B_.T @ (s * (u0[i] - w0[-1]))
grid = np.array([30, 100, 300, 1e3, 3e3, 1e4, 3e4, 1e5, 1e6, 1e9]); res, base, pick = np.zeros((3, 5)), np.zeros((3, 5)), []
for sp in range(3):
    for k in range(5):
        cells = part[sp] != k; pen0 = g["pen_of"](TH[sp, k]); Hs, cs = H[cells].sum(0), c[cells].sum(0); L = np.zeros(len(grid))
        for j in range(5):
            if j == k: continue
            m = cells & (part[sp] == j); Hm, cm = H[m].sum(0), c[m].sum(0)
            for a, v in enumerate(grid): w = np.linalg.solve(Hs - Hm + np.diag(np.r_[pen0, np.full(K, v)]), cs - cm); L[a] += .5 * w @ Hm @ w - cm @ w
        v = grid[L.argmin()]; pick.append(v); w = np.linalg.solve(Hs + np.diag(np.r_[pen0, np.full(K, v)]), cs); r = SP[sp] == k; b = np.linalg.solve(Hs[:p, :p] + np.diag(pen0), cs[:p]); res[sp, k], base[sp, k] = auc_(XE[r] @ w.astype(np.float32), y[r]), auc_(X[r] @ b.astype(np.float32), y[r])
d = (res - base) * 1e5; print(f"{which:<11}{K:>4} columns | base {base[0].mean():.6f} -> {res[0].mean():.6f} | " + " | ".join(f"{v.mean():+.2f} {int((v > 0).sum())}/5" for v in d) + f" | our folds {d[0].round(1).tolist()} | penalty {sorted(set(pick[:5]))} [{time.time() - t0:.0f} s]", flush=True)
