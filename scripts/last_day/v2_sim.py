"""Does the method work? Test on training rows with known answers. 299,867 random rows play the test set, 20 % of them the public board.
F = our file 13 + noise fitted to the public rows (about 1,000 random groups of rows, like the fits to about 1,000 public scores). We only know the public scores (5 decimals) of F and of our own files.
python v2_sim.py seed groups"""
import sys; from v1_lib import *; from v1_lib import R, D
seed, G = int(sys.argv[1]), int(sys.argv[2]); rng = np.random.default_rng(seed); yf = np.load(D + "yf.npy", mmap_mode="r"); import pandas as pd
y = (pd.read_csv(R + "data/train.csv", usecols=["attrition"]).attrition == "Yes").to_numpy(); L = {k: np.load(D + f"f{k}.npz")["oof"] for k in ("15", "17", "18")}; P13 = np.load(D + "P13.npy").astype(float)
if P13.min() >= 0 and P13.max() <= 1: P13 = np.log(np.clip(P13, 1e-6, 1 - 1e-6) / (1 - np.clip(P13, 1e-6, 1 - 1e-6)))
L["13"] = P13; X = np.load(D + "X13n.npy", mmap_mode="r"); sub = np.sort(rng.choice(len(y), 299867, replace=False)); y = y[sub]; n = len(sub); L = {k: a[sub] for k, a in L.items()}
for j in (0, 1, 2, 8, 20, 40): L[f"col{j}"] = np.asarray(X[sub, j], float)
pub = np.zeros(n, bool); pub[rng.choice(n, n // 5, replace=False)] = True; U, V = (pub & y).astype(float), (pub & ~y).astype(float); Up, Vp = (~pub & y).astype(float), (~pub & ~y).astype(float)
s = lambda a: 1 / (1 + np.exp(-a)); p13 = s(L["13"]); g = rng.integers(0, G, n); r = np.bincount(g, pub * (y - p13), G); q = np.bincount(g, .2 * p13 * (1 - p13), G); F = L["13"] + (r / (q + .0))[g] * .9
# the lineage: two small steps around F whose scores are also known
other = rng.integers(0, G, n); e = rng.normal(size=G)[other]; F1, F2 = F + .02 * e, F - .03 * e + .01 * rng.normal(size=G)[g]
files = {**L, "F": F, "F1": F1, "F2": F2}; names = list(files); O = [order(files[k]) for k in names]; true = np.array([auc(o, U, V) for o in O]); seen = true.round(5); priv = np.array([auc(o, Up, Vp) for o in O])
u, v, lam = fit(O, seen, s(L["18"]), verbose=seed == 0); best = np.log(u / v); base = true[names.index("F")]; bp = priv[names.index("F")]
def show(name, r): o = order(r); a = auc(o, u, v); t = auc(o, U, V); return f"{name}: predicted {(a - auc(O[names.index('F')], u, v)) * 1e5:+.1f} real {(t - base) * 1e5:+.1f} (private {(auc(o, Up, Vp) - bp) * 1e5:+.1f})"
out = [f"seed {seed}, F {base:.5f} against file 13 {true[names.index('13')]:.5f} and file 18 {true[names.index('18')]:.5f}"]
for t in (.25, .5, 1.0): out.append(show(f"F + {t} (18 - 13)", F + t * (L["18"] - L["13"])))
out.append(show("best ranking", best)); print(" | ".join(out), flush=True)
