"""What does the jump measure? The same number for random halves of each fold and for the 10-fold halves of other seeds. If only the seed-42 halves jump, the file depends on them; if all halves jump, the number itself is wrong."""
import sys; sys.argv = sys.argv[:1] + ["62"]; from gate13 import *; from sklearn.model_selection import StratifiedKFold; t0 = time.time(); X = np.asarray(X0); z = np.load(D + "new_banks.npz"); nb = [str(k) for k in z["names"]]
OW = X[:, [nmX.index("ours:" + k) for k in ("points", "stumps", "trees")]].astype(np.float64); PO = np.column_stack([np.ones(n), OW, OW ** 2, OW[:, 2] ** 3]); INV = [np.linalg.pinv(PO[fold == k]) for k in range(5)]
def ten(seed):
    f = np.zeros(n, int)
    for k, (_, b) in enumerate(StratifiedKFold(10, shuffle=True, random_state=seed).split(y, y)): f[b] = k
    return f
f10 = ten(42); print("which 10-fold parts lie in each of our folds:", {k: {int(a): int(b) for a, b in enumerate(np.bincount(f10[fold == k], minlength=10)) if b} for k in range(5)})
H = {"10-fold halves, seed 42": f10 % 2 == 0, "random halves 1": np.random.default_rng(1).random(n) < .5, "random halves 2": np.random.default_rng(2).random(n) < .5, "10-fold, seed 7": ten(7) % 2 == 0, "first / second half of the file": np.arange(n) < n / 2, "even / odd row": np.arange(n) % 2 == 0}
V = {k: z["oof"][:, nb.index(k)] for k in ("areebbb:gam_c0.1", "areebbb:glm_ga2m_k5", "areebbb:gamboost_l4_lgb", "areebbb:xgb_te_d3", "monya1:lgb_pairs_glminit", "abulrob:cat_tuned0")} | {"NEW tabm": np.load(D + "new_cols.npz")["oof"][:, 0], "our file 15": std(np.load(D + "f15.npz")["oof"])[0], "mamarin:xgb_d3_value_te": X[:, nmX.index("mamarin:xgb_d3_value_te")], "vedant:gpt2": X[:, nmX.index("vedant:gpt2")]}
print(f"{'':<28}" + " | ".join(f"{k:>14}" for k in ("10f seed 42", "random 1", "random 2", "10f seed 7", "file halves", "even/odd")))
for nm, v in V.items():
    v = np.asarray(v, np.float64); R_ = np.zeros(n)
    for k in range(5): r = fold == k; R_[r] = v[r] - PO[r] @ (INV[k] @ v[r])
    out = []
    for h in H.values():
        s = 0
        for k in range(5):
            r = np.where(fold == k)[0]
            for w in (R_[r], R_[r] * PO[r][:, 3]): a = h[r]; s += (w[a].mean() - w[~a].mean()) ** 2 / (w[a].var() / a.sum() + w[~a].var() / (~a).sum())
        out.append(s)
    print(f"{nm:<28}" + " | ".join(f"{s:14.0f}" for s in out) + f"   (what is left after our three models: {R_.std():.3f})", flush=True)
print("%.0f s" % (time.time() - t0))
