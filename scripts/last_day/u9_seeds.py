"""Has a file seen labels of the scored fold through another split? For split seed s: rows of fold k in the same part (not seen by such a file) against rows of fold k in the other parts (seen). python u9_seeds.py seed parts"""
from gate13 import *; import pandas as pd; from sklearn.model_selection import StratifiedKFold; seed, parts = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time()
z = np.load(D + "new_cols.npz"); N = R + "bank_new/anshuman375/375v2_Track_16u_"; V = {"tabm": z["oof"][:, 0 if str(z["names"][0]) == "tabm" else 1], "Solus Arm1": std(np.load(N + "Arm1_Anchor_Plus_361v3_BlendMT_oof.npy").ravel())[0], "Solus Arm3": std(np.load(N + "Arm3_FullPool_Wave3_Bagged_HillClimb_oof.npy").ravel())[0], "our gpt2_bag19": np.asarray(X0[:, 63])}
P13 = np.load(D + "P13.npy"); p = 1 / (1 + np.exp(-P13)); q = p * (1 - p); e = y - p; X = np.asarray(X0)
tr = pd.read_csv([os.path.join(r, x) for r, _, fs in os.walk(R + "data") for x in fs if x == "train.csv"][0]); Z = []
for c in [c for c in tr if c not in ("id", "attrition")]: v = tr[c] if tr[c].nunique() <= 60 else pd.qcut(tr[c], 20, labels=False, duplicates="drop"); Z.append(pd.get_dummies(v.astype(str), dtype=np.float32).to_numpy())
Z = np.hstack(Z); Z = Z[:, Z.sum(0) > 1500]; I = np.eye(Z.shape[1]) * 60; m = np.zeros(n, int)
for k, (_, b) in enumerate(StratifiedKFold(parts, shuffle=True, random_state=seed).split(y, y)): m[b] = k
ch = np.random.default_rng(1).integers(0, 4, n); S = {}
for k in range(5):
    for g in range(parts):
        for c in range(4): r = np.where((fold == k) & (m == g) & (ch == c))[0]; v = Z[r]; S[k, g, c] = ((v * q[r][:, None]).T @ v, v.T @ e[r])
same, other = np.zeros(n, np.float32), np.zeros(n, np.float32)
for k in range(5):
    for g in range(parts):
        o_ = [np.linalg.solve(sum(S[k, h, c][0] for c in range(3)) + I, sum(S[k, h, c][1] for c in range(3))) for h in range(parts) if h != g]; bo = np.mean(o_, 0).astype(np.float32); one = o_[0].astype(np.float32)
        for c in range(4): r = np.where((fold == k) & (m == g) & (ch == c))[0]; w = np.linalg.solve(sum(S[k, g, d][0] for d in range(4) if d != c) + I, sum(S[k, g, d][1] for d in range(4) if d != c)).astype(np.float32); same[r] = Z[r] @ w; other[r] = Z[r] @ one
G = np.hstack([X, np.ones((n, 1), np.float32)]).astype(np.float64); HH = (G * q[:, None]).T @ G + np.eye(66) * 1e-3; dr = (other - same).astype(np.float64); out = []
for nm, v in V.items(): v = np.asarray(v, np.float64); drop = 63 if nm == "our gpt2_bag19" else -1; keep = [j for j in range(66) if j != drop]; u = v - G[:, keep] @ np.linalg.solve(HH[np.ix_(keep, keep)], (G[:, keep] * q[:, None]).T @ v); t = q * u * dr; out.append(f"{nm} {t.sum() / np.sqrt((t ** 2).sum()):+.1f}")
print(f"split seed {seed:>4}, {parts:>2} parts: z = " + " | ".join(out) + f" [{time.time() - t0:.0f} s]", flush=True)
