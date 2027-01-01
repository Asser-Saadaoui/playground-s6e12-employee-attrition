"""GPT-2 one-fold test: do the two column orders add anything to the 74 clean members on fold 0? Weights and score both inside fold 0 (5 parts), same rows for all."""
from clean import *
D = R + "gpt2_test/out/"; r0 = np.where(fold == 0)[0]; z = {k: np.load(D + f"{k}_f0.npz") for k in ("drivers_last", "mixed")}
for k in z: print(k, {a: z[k][a].shape for a in z[k].files})
def pick(q):
    for a in q.files:
        if q[a].shape[:1] == (len(r0),) and q[a].dtype.kind == "f": return (q[a] if q[a].ndim == 1 else q[a][:, 1] - q[a][:, 0]).astype(np.float64)
G = np.stack([pick(z[k]) for k in z], 1); y0 = y[r0].astype(np.int64)
def a0(s, q=slice(None)):
    rk = pd.Series(s[q]).rank().to_numpy(); t = y0[q]; P = t.sum(); return (rk[t == 1].sum() - P * (P + 1) / 2) / (P * (len(t) - P))
v = nk.index("vedant:gpt2"); X = np.asarray(A[r0][:, SETS["+ giraffe trees"]]); print("alone on fold 0:", {k: round(a0(G[:, i]), 6) for i, k in enumerate(z)}, "| both", round(a0(G.mean(1)), 6), "| vedant's GPT-2", round(a0(np.asarray(A[r0, v])), 6), "| with both ours", round(a0(np.asarray(A[r0, v]) / np.asarray(A[r0, v]).std() + G.mean(1) / G.mean(1).std()), 6))
Gs = ((G - G.mean(0)) / G.std(0)).astype(np.float32); out = []
for seed in range(3):
    g = np.random.default_rng(seed).integers(0, 5, len(r0))
    for tag, Q in (("74", X), ("74 + 2 GPT-2", np.hstack([X, Gs])), ("74 + shuffled", np.hstack([X, Gs[np.random.default_rng(9).permutation(len(Gs))]]))):
        o = np.zeros(len(r0)); w = None
        for k in range(5): a = g != k; w = fit_lr(Q[a], y0[a], .02, w); o[~a] = Q[~a] @ w[:-1]
        out.append((seed, tag, np.mean([a0(o, g == k) for k in range(5)])))
t = pd.DataFrame(out, columns=["split", "stack", "auc"]).pivot(index="split", columns="stack", values="auc"); print((t.sub(t["74"], axis=0) * 1e5).round(1).assign(auc74=t["74"].round(6)))
