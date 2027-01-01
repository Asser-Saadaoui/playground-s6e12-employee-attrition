"""Reference for the agreement with labels of the scored fold: the same measurement for OUR stack (honest) and the Solus stack, seen from the weaker base of 62 models without readers. And: how far do the stacks move on train and on test?"""
from gate13 import *; import pandas as pd; from t4_far import match, ID; t0 = time.time(); X = np.asarray(X0); base = X[:, :62]; P, w = np.zeros(n), None
for k in range(5): a = fold != k; w = fit_lr(base[a], y[a], .01, w); P[~a] = base[~a] @ w[:-1] + w[-1]
p = 1 / (1 + np.exp(-P)); q = p * (1 - p); e = y - p; tr = pd.read_csv([os.path.join(r, x) for r, _, fs in os.walk(R + "data") for x in fs if x == "train.csv"][0]); Z = []
for c in [c for c in tr if c not in ("id", "attrition")]: v = tr[c] if tr[c].nunique() <= 60 else pd.qcut(tr[c], 40, labels=False, duplicates="drop"); Z.append(pd.get_dummies(v.astype(str), dtype=np.float32).to_numpy())
Z = np.hstack(Z); Z = Z[:, Z.sum(0) > 300]; I = np.eye(Z.shape[1]) * 60; ch = np.random.default_rng(1).integers(0, 5, n); rin = np.zeros(n, np.float32)
for k in range(5):
    S = {}
    for c in range(5): r = np.where((fold == k) & (ch == c))[0]; v = Z[r]; S[c] = ((v * q[r][:, None]).T @ v, v.T @ e[r])
    for c in range(5): r = np.where((fold == k) & (ch == c))[0]; rin[r] = Z[r] @ np.linalg.solve(sum(S[d][0] for d in range(5) if d != c) + I, sum(S[d][1] for d in range(5) if d != c)).astype(np.float32)
def rank_to(v, ref):
    o = np.empty(n)
    for k in range(5): r = np.where(fold == k)[0]; o[r[np.argsort(v[r], kind="stable")]] = np.sort(ref[r])
    return o
o17 = sum(np.load(D + f"u7_{w_}n_own.npz")["O"][0].astype(np.float64) for w_ in ("13", "14")) / 2; f15 = np.load(D + "f15.npz"); N = R + "bank_new/"; so = np.load(N + "anshuman375/375v2_Track_16u_Arm1_Anchor_Plus_361v3_BlendMT_oof.npy").ravel().astype(np.float64); st = np.load(N + "anshuman375/375v2_Track_16u_Arm1_Anchor_Plus_361v3_BlendMT_test.npy").ravel().astype(np.float64); N22 = N + "anshuman375/t22/375v2_Track_22u_Arm1_Anchor_Plus_361v3_BlendMT_"; so22, st22 = np.load(N22 + "oof.npy").ravel().astype(np.float64), np.load(N22 + "test.npy").ravel().astype(np.float64); dh = pd.read_csv(N + "stack_dhananjay/stack_oof.csv").iloc[:, 1].to_numpy(float); dt = pd.read_csv(N + "stack_dhananjay/stack_test.csv").set_index("id").loc[ID].iloc[:, 0].to_numpy(float); fh = pd.read_csv(N + "stack_firefox/stack_oof.csv").iloc[:, 1].to_numpy(float); ft = pd.read_csv(N + "stack_firefox/submission.csv").set_index("id").loc[ID].iloc[:, 0].to_numpy(float)
b0 = fauc(P); G = np.stack([np.ones(n), P], 1); print("base: 62 models without readers, CV %.6f\nsquared agreement should grow in proportion to the gain, if the gain is honest" % b0.mean())
for nm, v in (("our file 15 (honest)", f15["oof"]), ("our stacks + two networks (honest)", o17), ("Solus Arm1 (16u)", so), ("Solus Arm1 (22u)", so22), ("Dhananjay (has 10-fold members)", dh), ("firefox0331 (has 10-fold members)", fh)):
    v = rank_to(np.asarray(v, np.float64), P); u = v - G @ np.linalg.solve((G * q[:, None]).T @ G, (G * q[:, None]).T @ v); a = (q * u * rin).sum() / np.sqrt((q * u ** 2).sum() * (q * rin ** 2).sum()); g = (fauc(v) - b0).mean() * 1e5; print(f"  {nm:<36} gain {g:+6.2f} | agreement {a:+.4f} | squared / gain {a * a / max(g, .1) * 1e4:6.2f}", flush=True)
ref_o, ref_t = f15["oof"], np.sort(f15["test"]); m_ = lambda v: ref_t[np.argsort(np.argsort(v, kind="stable"), kind="stable")]; pt = 1 / (1 + np.exp(-f15["test"])); qt = pt * (1 - pt); po = 1 / (1 + np.exp(-ref_o)); qo = po * (1 - po)
for nm, o, t in (("Solus 16u", so, st), ("Solus 22u", so22, st22), ("Dhananjay", dh, dt), ("firefox0331", fh, ft)): a, b = (qo * (rank_to(o, ref_o) - ref_o) ** 2).mean() / 2 * 1e5, (qt * (m_(t) - f15["test"]) ** 2).mean() / 2 * 1e5; print(f"  movement away from file 15, {nm:<12}: train {a:5.1f}, test {b:5.1f}, ratio {b / a:.2f}")
print("%.0f s" % (time.time() - t0))
