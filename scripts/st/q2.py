from quick import *
t0 = time.time(); src = np.array([x.split(":")[0] for x in NM]); M = list(np.where((src != "te") & (src != "tok"))[0]); TEi, TK = list(np.where(src == "te")[0]), list(np.where(src == "tok")[0])
b = cv(ridge(.1), M, show="148, ridge 0.1")
for nm, S in (("rates", TEi), ("tokens", TK)):
    for C in (.1, 1, 10): cv(ridge(C), M + S, base=b, show=f"148 + {nm}, ridge {C}")
for C in (1, 10): cv(ridge(C), M, base=b, show=f"148, ridge {C}")
# which token column carries it
S = M + TK; full = cv(ridge(1), S, 1); res = []
for t in TK: r = cv(ridge(1), [i for i in S if i != t], 1); res.append(((full - r).mean() * 1e5, t - TK[0]))
print("loss without one token column:", [(k, round(v, 2)) for v, k in sorted(res, reverse=True)[:12]]); print("%.0f s" % (time.time() - t0))
L = np.asarray(X[:200000, TK]); print("sd of raw columns are standardised; corr with fo10_mean:", {k: round(np.corrcoef(L[:, k], np.asarray(X[:200000, NM.index('samet:fo10_mean')]))[0, 1], 3) for k in range(0, 39, 4)})
