from gate13 import *
t0 = time.time(); N = R + "bank_new/"; dj = N + "dhananjayk2609_s6e12-attrition-own-members/"; L = {k: np.load(dj + k + "_oof.npy", allow_pickle=False) for k in ("glm_spline", "glm_value", "lgb_orig", "lgb_raw", "xgb_orig")}; L["own_dfm"] = np.load(N + "lucifer19_golden-signal-s6e12-members/own_dfm_s0_oof.npy", allow_pickle=False)
for k, v in L.items(): L[k] = std(lo(v))[0]; print(f"{k:<12} alone {fauc(L[k]).mean():.6f}", flush=True)
gate("control: file 13 column shuffled", [L["own_dfm"][np.random.default_rng(0).permutation(n)]]); gate("+ dhananjay, 5 own models", [L[k] for k in list(L)[:5]]); gate("+ lucifer19 own DeepFM", [L["own_dfm"]]); gate("+ all six", list(L.values()))
z = np.load(N + "angjustinl_s6e12-gpt2-field-orders/field_orders.npz", allow_pickle=False); print("angjustinl folds equal ours:", [bool(np.array_equal(z[f"valid_idx_{k}"], np.where(fold == k)[0])) for k in (0, 1)], "| order", list(z["order_a"])[:6], "...", list(z["order_a"])[-3:])
q = np.load(R + "seq/out1/gpt2_orders.npz"); f = q["done"].all(1); G = q["oof"][f]; print("our readers per fold", q["done"].sum(0).tolist(), "complete", int(f.sum()))
P13 = np.load(D + "P13.npy")
for k in (0, 1):
    r = fold == k; a, b = z[f"A_valid_{k}"], z[f"B_valid_{k}"]; m = G[:, r].mean(0); f1 = lambda s: auc_(s, y[r]); print(f"fold {k}: reader A {f1(a):.6f}, B {f1(b):.6f}, A+B {f1(a + b):.6f} | our single readers {np.mean([f1(v) for v in G[:, r]]):.6f}, mean of 19 {f1(m):.6f}, 19 + A + B {f1(m * 19 + a + b):.6f} | file 13 {f1(P13[r]):.6f}", flush=True)
    X = np.asarray(X0)[r]; t = y[r]; s0 = []; s1 = []
    for seed in range(3):
        g = np.random.default_rng(seed).integers(0, 5, r.sum()); w0 = w1 = None; X1 = np.hstack([X, ((a - a.mean()) / a.std())[:, None], ((b - b.mean()) / b.std())[:, None]]).astype(np.float32)
        for j in range(5): e = g != j; w0 = fit_lr(X[e], t[e], .01, w0); w1 = fit_lr(X1[e], t[e], .01, w1); s0.append(auc_(X[~e] @ w0[:-1], t[~e])); s1.append(auc_(X1[~e] @ w1[:-1], t[~e]))
    d = (np.array(s1) - np.array(s0)).reshape(3, 5).mean(1) * 1e5; print(f"   inside fold {k}: A and B on top of file 13: {d.mean():+.2f} {d.round(2).tolist()} | weights {w1[-3:-1].round(3).tolist()}", flush=True)
print("%.0f s" % (time.time() - t0))
