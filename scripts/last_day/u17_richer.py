"""Is there something better than 30 % ours + 70 % Solus? A small logistic regression on few columns, and a share that depends on the risk. Honest: fitted on four folds, scored on the fifth. Reference = file 18."""
from gate13 import *; t0 = time.time(); N = R + "bank_new/anshuman375/"; A1 = "Arm1_Anchor_Plus_361v3_BlendMT_oof.npy"; o17, o18 = np.load(D + "f17.npz")["oof"], np.load(D + "f18.npz")["oof"]
def rank_to(v, ref):
    o = np.empty(n)
    for k in range(5): r = np.where(fold == k)[0]; o[r[np.argsort(v[r], kind="stable")]] = np.sort(ref[r])
    return o
s16, s22 = [rank_to(np.load(N + f).ravel().astype(np.float64), o17) for f in ("375v2_Track_16u_" + A1, "t22/375v2_Track_22u_" + A1)]; X = np.asarray(X0); nc = np.load(D + "new_cols.npz")["oof"]; b = fauc(o18); so = (s16 + s22) / 2; S = o18.std()
read = {"readers": X[:, 62:65], "two networks": nc[:, :2], "our three models": X[:, [nmX.index("ours:" + k) for k in ("points", "stumps", "trees")]], "gen mean": X[:, [i for i, v in enumerate(nmX) if "gen" in v.lower()]].mean(1, keepdims=True)}
def show(tag, o): d = (fauc(o) - b) * 1e5; print(f"{tag:<58} {d.mean():+.2f} ({(d > 0).sum()}/5: {d.round(1).tolist()})", flush=True)
def lr(cols, C=.01, off=None):
    G = np.column_stack(cols).astype(np.float32); o = np.zeros(n); G = (G - G.mean(0)) / G.std(0)
    for k in range(5): a = fold != k; w = fit_lr(G[a], y[a], C); o[~a] = G[~a] @ w[:-1] + w[-1]
    return o
print("file 18 %.6f" % b.mean()); show("logistic regression: ours, 16u, 22u", lr([o17, s16, s22])); show("ours, Solus", lr([o17, so]))
for k, v in read.items(): show("ours, Solus + " + k, lr([o17, so, v]))
show("ours, Solus + all of them", lr([o17, so, *read.values()]))
q = np.quantile(so, [.5, .8]); g = np.digitize(so, q); o = np.zeros(n); best = []
for k in range(5):
    a = fold != k; w = []
    for h in range(3): r = a & (g == h); L = [np.logaddexp(0, (1 - t) * o17[r] + t * so[r]).mean() - (y[r] * ((1 - t) * o17[r] + t * so[r])).mean() for t in np.arange(0, 1.01, .1)]; w.append(np.arange(0, 1.01, .1)[int(np.argmin(L))])
    best.append(w); t = np.array(w)[g[~a]]; o[~a] = (1 - t) * o17[~a] + t * so[~a]
show("share of Solus by risk level (low, middle, high)", o); print("   shares chosen:", [[round(float(v), 1) for v in w] for w in best]); print("%.0f s" % (time.time() - t0))
