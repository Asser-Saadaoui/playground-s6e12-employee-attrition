"""Same game as v3_sim.py. The starting belief is now F + beta * (file 18 - file 15): the better honest stack goes in directly, then the known public scores correct it. Which beta gives the best real gain, and is the prediction honest?
python v6_sim.py seed kind"""
import sys; from v1_lib import *; from v1_lib import R, D; import pandas as pd
seed, kind = int(sys.argv[1]), int(sys.argv[2]); rng = np.random.default_rng(500 + seed); s = lambda a: 1 / (1 + np.exp(-a)); lo = lambda q: np.log(np.clip(q, 1e-6, 1 - 1e-6) / (1 - np.clip(q, 1e-6, 1 - 1e-6)))
y = (pd.read_csv(R + "data/train.csv", usecols=["attrition"]).attrition == "Yes").to_numpy(); sub = np.sort(rng.choice(len(y), 299867, replace=False)); y = y[sub]; n = len(sub)
P13 = np.load(D + "P13.npy").astype(float); P13 = lo(P13) if P13.min() >= 0 and P13.max() <= 1 else P13; L = {"13": P13[sub]}
for k in ("15", "17", "18"): L[k] = np.load(D + f"f{k}.npz")["oof"][sub]
X = np.load(D + "X13n.npy", mmap_mode="r"); C = np.empty((n, X.shape[1]), np.float32)
for j in range(0, len(X), 100000): m = (sub >= j) & (sub < j + 100000); C[m] = X[j:j + 100000][sub[m] - j]
mix = lambda c, w: (1 - w) * L["13"] + w * C[:, c].mean(1) * L["13"].std() / C[:, c].mean(1).std()
for j in range(12): L[f"mean{j}"] = mix(rng.choice(C.shape[1], 6, replace=False), .5)
pub = np.zeros(n, bool); pub[rng.choice(n, n // 5, replace=False)] = True; U, V = (pub & y).astype(float), (pub & ~y).astype(float)
H = np.load(D + "f17_14.npz")["oof"][sub]; H = H + .1 * (L["18"] - L["17"]); ph = s(H); M = 180; OK, sc = [], []
for _ in range(M):
    k = H + .45 * rng.normal(size=300)[rng.integers(0, 300, n)] if kind == 1 else mix(rng.choice(C.shape[1], rng.integers(1, 9), replace=False), rng.uniform(.2, 1)) + .05 * rng.normal(size=300)[rng.integers(0, 300, n)]
    o = order(k); OK.append(o.astype(np.int32)); sc.append(round(auc(o, U, V), 5))
u, v, _ = fit(OK, sc, ph, rounds=3); F = np.log(u / v); del OK, C
O = [order(a) for a in L.values()] + [order(F)]; true = np.array([auc(o, U, V) for o in O]); seen = true.round(5); base = true[-1]; Dn = L["18"] - L["15"]; out = [f"seed {seed} kind {kind} F {base:.5f}"]
for b in (0, .3, .6, .9, 1.2):
    q = s(F + b * Dn); miss = (seen[3] - auc(O[3], q, 1 - q)) * 1e5; u, v, _ = fit(O, seen, q, rounds=4); o = order(np.log(u / v)); out.append(f"beta {b}: miss of 18 {miss:+.1f}, pred {(auc(o, u, v) - auc(O[-1], u, v)) * 1e5:+.1f} real {(auc(o, U, V) - base) * 1e5:+.1f}")
print(" | ".join(out), flush=True)
