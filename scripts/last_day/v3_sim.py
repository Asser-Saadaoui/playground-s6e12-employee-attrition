"""Which way of improving a file fitted to the public scores keeps its promise? Same game as v2_sim.py, but F is built from another honest stack (our wide one), contains a tenth of the step towards file 18, and its noise is fitted
either to groups of rows (kind 0) or with the scores of 300 random rankings (kind 1). A = F + t (18 - 13), t chosen by the prediction. B = F is the starting belief, corrected with the public scores of our own files. python v3_sim.py seed kind"""
import sys; from v1_lib import *; from v1_lib import R, D; import pandas as pd
seed, kind = int(sys.argv[1]), int(sys.argv[2]); rng = np.random.default_rng(100 + seed); s = lambda a: 1 / (1 + np.exp(-a)); lo = lambda q: np.log(np.clip(q, 1e-6, 1 - 1e-6) / (1 - np.clip(q, 1e-6, 1 - 1e-6)))
y = (pd.read_csv(R + "data/train.csv", usecols=["attrition"]).attrition == "Yes").to_numpy(); sub = np.sort(rng.choice(len(y), 299867, replace=False)); y = y[sub]; n = len(sub)
P13 = np.load(D + "P13.npy").astype(float); P13 = lo(P13) if P13.min() >= 0 and P13.max() <= 1 else P13; L = {"13": P13[sub]}
for k in ("15", "17", "18"): L[k] = np.load(D + f"f{k}.npz")["oof"][sub]
X = np.load(D + "X14n.npy", mmap_mode="r"); C = np.asarray(X[sub[0]:sub[-1] + 1])[sub - sub[0]].astype(np.float32)
for j in range(12):   # stand-ins for our older, weaker files: means of random columns
    c = rng.choice(C.shape[1], 6, replace=False); L[f"mean{j}"] = .5 * L["13"] + .5 * C[:, c].mean(1) * L["13"].std() / C[:, c].mean(1).std()
pub = np.zeros(n, bool); pub[rng.choice(n, n // 5, replace=False)] = True; U, V = (pub & y).astype(float), (pub & ~y).astype(float); Up, Vp = (~pub & y).astype(float), (~pub & ~y).astype(float)
H = np.load(D + "f17_14.npz")["oof"][sub]; H = H + .1 * (L["18"] - L["17"]); ph = s(H)
if kind == 0:
    G = 900; g = rng.integers(0, G, n); r = np.bincount(g, pub * (y - ph), G); q = np.bincount(g, .2 * ph * (1 - ph), G); F = H + .85 * (r / q)[g]
else:
    M = 300; K = []
    for _ in range(M):
        if kind == 1: K.append(H + .35 * rng.normal(size=400)[rng.integers(0, 400, n)])
        else: c = rng.choice(C.shape[1], rng.integers(1, 9), replace=False); m = C[:, c].mean(1); w = rng.uniform(.2, 1); K.append((1 - w) * L["13"] + w * m * (L["13"].std() / m.std()) + .03 * rng.normal(size=400)[rng.integers(0, 400, n)])
    OK = [order(k) for k in K]; sc = np.array([auc(o, U, V) for o in OK]).round(5); u, v, _ = fit(OK, sc, ph, rounds=4); F = np.log(u / v); del K, OK
names = list(L) + ["F"]; O = [order(a) for a in L.values()] + [order(F)]; true = np.array([auc(o, U, V) for o in O]); seen = true.round(5); base = true[-1]; bp = auc(O[-1], Up, Vp); out = [f"seed {seed} kind {kind} F {base:.5f}, 13 {true[0]:.5f}, 18 {true[names.index('18')]:.5f}"]
def show(nm, r, u, v): o = order(r); return f"{nm} pred {(auc(o, u, v) - auc(O[-1], u, v)) * 1e5:+.1f} real {(auc(o, U, V) - base) * 1e5:+.1f} (priv {(auc(o, Up, Vp) - bp) * 1e5:+.1f})"
u, v, _ = fit(O, seen, s(L["18"])); T = (0, .2, .4, .6, .8, 1, 1.25, 1.5); pr = [auc(order(F + t * (L["18"] - L["13"])), u, v) for t in T]; t = T[int(np.argmax(pr))]; out.append(show(f"A t={t}", F + t * (L["18"] - L["13"]), u, v))
# B: temperature of F so that its expected score is the known one, then correct with our own scores
f0 = F - F.mean(); best = min(np.linspace(.6, 1.2, 25), key=lambda k: abs(auc(O[-1], *(lambda z: (z, 1 - z))(s(k * f0 + H.mean()))) - seen[-1])); z = s(best * f0 + H.mean()); u, v, _ = fit(O, seen, z); out.append(show(f"B (scale {best:.2f})", np.log(u / v), u, v))
for h in (.5,): out.append(show(f"B half", F + h * (np.log(u / v) - best * f0 - H.mean()) / best, u, v))
print(" | ".join(out), flush=True)
