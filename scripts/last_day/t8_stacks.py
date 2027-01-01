"""Two finished stacks of other people (with training predictions) blended with file 13. Is their CV real, or lifted by 10-fold and second-level members?"""
from gate13 import *; import pandas as pd; sys.argv = ["x"]; t0 = time.time(); N = R + "bank_new/"; from t4_far import match, s13, ID
f10 = np.load(R + "st/f10.npy"); P13 = np.load(D + "P13.npy"); b = fauc(P13); print("file 13 %.6f" % b.mean()); rnd = np.random.default_rng(0).random(n) < .5
def jump(v):
    """10-fold members inside our 5 folds come from two models: the remainder against our own file jumps between the halves (about 10 = clean)"""
    t = [0, 0]
    for k in range(5):
        r = np.where(fold == k)[0]; x = P13[r]; A = np.stack([np.ones(len(r)), x, x ** 2, x ** 3], 1); e = v[r] - A @ np.linalg.lstsq(A[::3], v[r][::3], rcond=None)[0]; zz = (x - x.mean()) / x.std()
        for i, h in enumerate((f10[r] % 2 == 0, rnd[r])):
            for u in (e, e * zz): t[i] += (u[h].mean() - u[~h].mean()) ** 2 / (u[h].var() / h.sum() + u[~h].var() / (~h).sum())
    return t
def rank_to(v, ref): o = np.empty(len(v)); o[np.argsort(v, kind="stable")] = np.sort(ref); return o
for tag, fo, ft in (("dhananjay", "stack_dhananjay/stack_oof.csv", "stack_dhananjay/stack_test.csv"), ("firefox0331", "stack_firefox/stack_oof.csv", "stack_firefox/submission.csv")):
    o = pd.read_csv(N + fo); te = pd.read_csv(N + ft).set_index("id").loc[ID]; assert (o.id.to_numpy() == np.arange(n)).all(); o = o.iloc[:, 1].to_numpy(np.float64); t = te.iloc[:, 0].to_numpy(np.float64); a = fauc(o); so = np.empty(n)
    for k in range(5): r = fold == k; so[r] = rank_to(o[r], P13[r])
    q = 1 / (1 + np.exp(-P13)); q = q * (1 - q); d = so - P13; dt = match(t) - s13; pt = 1 / (1 + np.exp(-s13)); pt = pt * (1 - pt); j = jump(o)
    print(f"{tag}: alone {a.mean():.6f} ({(a - b).mean() * 1e5:+.1f}) | 10-fold sign {j[0]:.0f} (random halves {j[1]:.0f}) | difference to file 13: train {np.sqrt((d ** 2).mean()):.4f}, test {np.sqrt((dt ** 2).mean()):.4f} | gain if equally good: train {(q * d ** 2).mean() / 8 * 1e5:+.2f}, test {(pt * dt ** 2).mean() / 8 * 1e5:+.2f}")
    for w in (.2, .35, .5): g = (fauc((1 - w) * P13 + w * so) - b) * 1e5; print(f"    {w:.0%} of it: {g.mean():+.2f} {int((g > 0).sum())}/5 {g.round(1).tolist()}", flush=True)
print("%.0f s" % (time.time() - t0))
