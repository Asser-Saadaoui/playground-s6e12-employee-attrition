"""The complete stacks of 'Solus' (anshumansingh001): honest or not? Same tests as before: jump at the 10-fold border, preference between the halves of the scored fold, agreement with labels of the scored fold.
Then: how good are they next to ours, and does a mix help (CV)?"""
import sys; sys.argv = sys.argv[:1] + ["62"]; from gate13 import *; sys.path.insert(0, R + "st"); from wide import A, nk; from sklearn.model_selection import StratifiedKFold; t0 = time.time(); N = R + "bank_new/anshuman375/"
X = np.asarray(X0); P13 = np.load(D + "P13.npy"); p = 1 / (1 + np.exp(-P13)); q = p * (1 - p); ab, fo = np.load(D + "corr_ab.npz"), np.load(D + "corr_fold.npz"); G = np.hstack([X, np.ones((n, 1), np.float32)]).astype(np.float64); HH = (G * q[:, None]).T @ G + np.eye(66) * 1e-3; f10 = np.zeros(n, int)
for k, (_, b) in enumerate(StratifiedKFold(10, shuffle=True, random_state=42).split(y, y)): f10[b] = k
own = [nmX.index("ours:" + k) for k in ("points", "stumps", "trees")]; OW = X[:, own].astype(np.float64); PO = np.column_stack([np.ones(n), OW, OW ** 2, OW[:, 2] ** 3])
def sign(v):
    s = 0
    for k in range(5):
        r = np.where(fold == k)[0]; P = PO[r]; e = v[r] - P @ np.linalg.lstsq(P, v[r], rcond=None)[0]; h = f10[r] % 2 == 0
        for u in (e, e * P[:, 3]): s += (u[h].mean() - u[~h].mean()) ** 2 / (u[h].var() / h.sum() + u[~h].var() / (~h).sum())
    return s
def tests(v):
    v = np.asarray(v, np.float64); u = v - G @ np.linalg.solve(HH, (G * q[:, None]).T @ v); t = q * u * (ab["rb"] - ab["ra"]).astype(np.float64); s = np.sqrt((q * u ** 2).sum()); return sign(v), t.sum() / np.sqrt((t ** 2).sum()), (q * u * fo["rin"]).sum() / s / np.sqrt((q * fo["rin"] ** 2).sum())
z17 = [np.load(D + f"u7_{w}n_own.npz")["O"][0].astype(np.float64) for w in ("13", "14")]; ours = z17[0] + z17[1]; b13 = fauc(P13); bo = fauc(ours); print("ours: file 13 %.6f | both stacks with the two new networks %.6f (%+.2f, %d/5)" % (b13.mean(), bo.mean(), (bo - b13).mean() * 1e5, ((bo - b13) > 0).sum()), flush=True)
def rank_to(v, ref):
    o = np.empty(n)
    for k in range(5): r = np.where(fold == k)[0]; o[r[np.argsort(v[r], kind="stable")]] = np.sort(ref[r])
    return o
so = rank_to(ours, P13); print(f"{'':<34} alone      10-fold sign | halves z | agreement with the scored fold | mix 30 / 50 / 70 % with ours")
for a in ("Arm1_Anchor_Plus_361v3_BlendMT", "Arm3_FullPool_Wave3_Bagged_HillClimb", "Arm4_FullRow_LAPS_32bag_Wave3", "Arm5_ZeroDOF_RankBlend_Verified"):
    f = N + f"375v2_Track_16u_{a}_oof.npy"
    if not os.path.exists(f) or os.path.exists(f + ".pieces"): continue
    o = np.load(f, allow_pickle=False).ravel().astype(np.float64); v = rank_to(o, P13); j = tests(std(v)[0]); m = [(fauc((1 - w) * so + w * v) - bo) * 1e5 for w in (.3, .5, .7)]; print(f"{a:<34} {fauc(o).mean():.6f} {j[0]:8.0f}      | {j[1]:6.1f}   | {j[2]:+.4f}                         | " + " / ".join(f"{x.mean():+.2f} ({(x > 0).sum()}/5)" for x in m), flush=True)
for nm, v in (("our file 15", np.load(D + "f15.npz")["oof"]), ("samet:fo10_mean (10 folds)", np.asarray(A[:, nk.index("samet:fo10_mean")]))): j = tests(std(rank_to(np.asarray(v, np.float64), P13))[0]); print(f"{nm:<34} {fauc(v).mean():.6f} {j[0]:8.0f}      | {j[1]:6.1f}   | {j[2]:+.4f}")
print("%.0f s" % (time.time() - t0))
