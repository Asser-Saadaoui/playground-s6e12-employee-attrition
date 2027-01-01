"""Penalty per family of models, chosen inside the training folds only (log-loss in quadratic form, no look at the scored fold). Then AUC on the scored fold. Base folds + two other splits."""
from gate13 import *; import importlib.util
which = sys.argv[1]; t0 = time.time(); src = open(D + "t5_shrink.py").read().split("print(p,")[0]; exec(src)      # same sums H, c per part and the families
auc1 = np.array([auc_(X[:, j], y) for j in range(p)]) if p < 400 else None; gap = (auc1.max() - auc1) * 1e3      # how much weaker than the best member (0.001 AUC)
fams = list(dict.fromkeys(fam)); fi = np.array([fams.index(g) for g in fam]); K = len(fams)
def pen_of(th): return np.exp(th[fi] + (th[K] * np.minimum(gap, 5) if len(th) > K else 0))
def sol(Hs, cs, th): return np.linalg.solve(Hs + np.diag(pen_of(th)), cs)
def inner(cells, th, folds):
    """mean loss on left-out groups inside `cells`"""
    Hs, cs = H[cells].sum(0), c[cells].sum(0); L = 0
    for m in folds: w = sol(Hs - H[m].sum(0), cs - c[m].sum(0), th); L += .5 * w @ H[m].sum(0) @ w - c[m].sum(0) @ w
    return L
def tune(cells, folds, size, rounds=3):
    th = np.full(size, np.log(100.)); th[K:] = 0; best = inner(cells, th, folds); step = np.r_[np.full(K, 1.6), np.full(size - K, .4)]
    for r in range(rounds):
        for j in range(size):
            for sg in (1, -1):
                while True:
                    q = th.copy(); q[j] += sg * step[j]; v = inner(cells, q, folds)
                    if v < best - 1e-3 and abs(q[j]) < 12: th, best = q, v
                    else: break
        step = step / 2
    return th
if __name__ == "__main__":
    print(p, "columns", {g: int((fam == g).sum()) for g in fams}, "%.0f s" % (time.time() - t0), flush=True); C0 = .01 if p < 100 else .003; tot = {"one penalty (now)": [], "penalty per family": [], "per family + weaker models tighter": []}; TH = []
    for sp in range(3):
        for k in range(5):
            cells = part[sp] != k; r = SP[sp] == k; oth = [q for q in range(3) if q != sp][0]; folds = [cells & (part[sp] == j) for j in range(5) if j != k]
            Hs, cs = H[cells].sum(0), c[cells].sum(0); W = [np.linalg.solve(Hs + I / C0, cs)]; Xr, yr = X[r], y[r]
            for size in (K, K + 1): th = tune(cells, folds, size); W.append(sol(Hs, cs, th)); TH.append((size, th)) if sp == 0 else None
            for v, w in zip(tot.values(), W): v.append(auc_(Xr @ w.astype(np.float32), yr))
        print(f"split {sp} done [{time.time() - t0:.0f} s]", flush=True)
    b = np.array(tot["one penalty (now)"]).reshape(3, 5)
    for t, v in tot.items(): v = np.array(v).reshape(3, 5); d = (v - b) * 1e5; print(f"{t:<38} CV {v[0].mean():.6f} | " + " | ".join(f"{x.mean():+.2f} {int((x > 0).sum())}/5" for x in d) + f" | base folds {d[0].round(1).tolist()}", flush=True)
    for size in (K, K + 1): m = np.mean([t for s, t in TH if s == size], 0); print("chosen penalties:", {g: round(float(np.exp(m[i])), 1) for i, g in enumerate(fams)}, "weaker-model factor per 0.001 AUC: %.2f" % np.exp(m[K]) if size > K else "")
