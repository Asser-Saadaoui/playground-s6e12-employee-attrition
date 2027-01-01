"""Combinations of the family-penalty stacks, nested: penalties tuned on the training folds only. 65 and 125 columns share the same folds, so their scores can be averaged. Writes the held-out scores of the base split."""
from gate13 import *; t0 = time.time(); src5 = open(D + "t5_shrink.py").read().split("print(p,")[0]; src7 = open(D + "t7_nested.py").read(); src7 = src7[src7.index("fams = list("):src7.index('if __name__ == "__main__"')]; T = {}
for which in ("13", "14"):
    g = dict(globals()); sys.argv = ["x", which]; exec(src5, g); g["gap"] = (lambda a: (a.max() - a) * 1e3)(np.array([auc_(g["X"][:, j], y) for j in range(g["p"])])); exec(src7, g); T[which] = g; print(which, "ready %.0f s" % (time.time() - t0), flush=True)
def subspace(g, Hs, cs, th, share, m=40, seed=0):
    rng = np.random.default_rng(seed); p = g["p"]; pen = g["pen_of"](th) * share; w = np.zeros(p); must = np.where(g["fam"] == "gpt2")[0]
    for _ in range(m): q = np.union1d(rng.choice(p, int(share * p), replace=False), must); w[q] += np.linalg.solve(Hs[np.ix_(q, q)] + np.diag(pen[q]), cs[q]) / m
    return w
names_ = ["65 now (file 13)", "65 family", "65 family, 70% subsets", "125 now (file 14)", "125 family", "125 family, 70% subsets", "mean of 65 and 125 now", "mean of 65 and 125 family", "mean of 65 and 125 family subsets"]; S = np.zeros((len(names_), 3, n), np.float32)
for sp in range(3):
    for k in range(5):
        col = 0; r = T["13"]["SP"][sp] == k
        for which, C0 in (("13", .01), ("14", .003)):
            g = T[which]; cells = g["part"][sp] != k; folds = [cells & (g["part"][sp] == j) for j in range(5) if j != k]; Hs, cs = g["H"][cells].sum(0), g["c"][cells].sum(0); th = g["tune"](cells, folds, g["K"] + 1)
            for w in (np.linalg.solve(Hs + np.eye(g["p"]) / C0, cs), g["sol"](Hs, cs, th), subspace(g, Hs, cs, th, .7)): S[col, sp, r] = g["X"][r] @ w.astype(np.float32); col += 1
    S[6, sp], S[7, sp], S[8, sp] = S[0, sp] + S[3, sp], S[1, sp] + S[4, sp], S[2, sp] + S[5, sp]; print(f"split {sp} [{time.time() - t0:.0f} s]", flush=True)
F = np.array([[[auc_(S[i, sp][T["13"]["SP"][sp] == k], y[T["13"]["SP"][sp] == k]) for k in range(5)] for sp in range(3)] for i in range(len(names_))])
for i, t in enumerate(names_): d = (F[i] - F[0]) * 1e5; print(f"{t:<36} CV {F[i][0].mean():.6f} | " + " | ".join(f"{v.mean():+.2f} {int((v > 0).sum())}/5" for v in d) + f" | base folds {d[0].round(1).tolist()}", flush=True)
np.save(D + "combo_base.npy", S[:, 0]); json.dump(names_, open(D + "combo_names.json", "w")); print("%.0f s" % (time.time() - t0))
