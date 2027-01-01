"""Take the 0.84630 file as the starting belief and correct it with the public scores of our own 18 files. First: how well does it already explain them, and can a left-out score be predicted?"""
from v4_real import *
own = {k: read(R + f"subs/{k}.csv") for k in SUBS}; names = list(own); O = [order(a) for a in own.values()]; oF = order(F); seen = np.array([SUBS[k] for k in names]); m0 = .1779
def belief(k):   # F with a scale k and the right share of Yes
    f = k * (F - F.mean()); b = -1.5
    for _ in range(30): q = s(f + b); b -= (q.mean() - m0) / (q * (1 - q)).mean()
    return s(f + b)
ks = np.linspace(.8, 1.2, 81); e = [auc(oF, q, 1 - q) for q in map(belief, ks)]; k = float(ks[int(np.argmin(np.abs(np.array(e) - .84630)))]); q = belief(k)
print(f"scale of the public file's log-odds that makes its expected score 0.84630: {k:.3f} (at 1.000 it expects {auc(oF, belief(1.0), 1 - belief(1.0)):.5f})")
pred = np.array([auc(o, q, 1 - q) for o in O]); print("\nour files under the belief of the public file, unit 0.00001"); print(pd.DataFrame({"public": seen, "expected": pred.round(6), "miss": ((seen - pred) * 1e5).round(1)}, index=names).to_string())
allO, allS = O + [oF], np.append(seen, .84630); u, v, lam = fit(allO, allS, q); best = np.log(u / v); P = lambda r, u, v: (auc(order(r), u, v) - auc(oF, u, v)) * 1e5
print(f"\nbest ranking: predicted gain over the public file {P(best, u, v):+.1f} (a file with 0.84630 -> {.8463 + P(best, u, v) / 1e5:.5f})"); np.savez(D + "v5.npz", best=best, u=u, v=v, F=F, k=k)
print("\nleave one of our scores out and predict it"); err = []
for i, nm in enumerate(names):
    keep = [j for j in range(len(allO)) if j != i]; a, b, _ = fit([allO[j] for j in keep], allS[keep], q, rounds=4); err.append((seen[i] - auc(O[i], a, b)) * 1e5)
print(pd.DataFrame({"miss of the public file alone": ((seen - pred) * 1e5).round(1), "miss after our other 17 scores": np.round(err, 1)}, index=names).to_string()); print("typical miss: alone %.1f, with the other scores %.1f" % (np.abs((seen - pred) * 1e5).mean(), np.abs(err).mean()))
