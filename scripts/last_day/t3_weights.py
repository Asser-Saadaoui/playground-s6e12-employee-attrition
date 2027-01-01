"""On the test rows the reader average holds 95 networks (19 orders x 5 folds), on a train row 19. Is the stack weight of the readers too small for the test rows?
Imitation with labels: learn the weights with k readers, score the held-out rows with a cleaner average of 19. Compare with the weights learned on 19 directly."""
from gate13 import *
t0 = time.time(); q = np.load(R + "seq/out1/gpt2_orders.npz"); G = q["oof"][q["done"].all(1)].astype(np.float32); j = nmX.index("gpt2_bag19"); B = np.asarray(X0).copy(); rng = np.random.default_rng(0)
def fits(X): 
    w = None; W = []
    for k in range(5): a = fold != k; w = fit_lr(X[a], y[a], .01, w); W.append(w)
    return W
def ev(W, X): return np.array([auc_(X[fold == k] @ W[k][:-1], y[fold == k]) for k in range(5)])
C19 = std(G.mean(0))[0]; X19 = B.copy(); X19[:, j] = C19; W19 = fits(X19); e19 = ev(W19, X19); print("weights learned on 19, scored on 19: %.6f, reader weight %.3f" % (e19.mean(), np.mean([w[j] for w in W19])), flush=True)
for k in (1, 2, 4, 8):
    L = []
    for rep in range(3):
        c = rng.choice(len(G), k, replace=False); X = B.copy(); raw = G[c].mean(0); mu = np.array([raw[fold == f].mean() for f in range(5)]); sd = np.array([raw[fold == f].std() for f in range(5)]); X[:, j] = (raw - mu[fold]) / sd[fold]
        W = fits(X); own = ev(W, X); Xc = B.copy(); Xc[:, j] = (G.mean(0) - mu[fold]) / sd[fold]; cl = ev(W, Xc); L.append([(own - e19).mean() * 1e5, (cl - e19).mean() * 1e5, np.mean([w[j] for w in W])])
    L = np.array(L).mean(0); print(f"weights learned on {k:>2} readers (weight {L[2]:.3f}): scored on {k} {L[0]:+.2f}, scored on the clean 19 {L[1]:+.2f}  <- cost of the wrong weights  [{time.time() - t0:.0f} s]", flush=True)
