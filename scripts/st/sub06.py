"""Clean stack: first-level models only (74 members), weights from all train rows, test columns aligned."""
from clean import *
from scipy.stats import spearmanr
cols = SETS["+ giraffe trees"]; X, Y = np.asarray(A[:, cols]), np.asarray(B[:, cols]); t0 = time.time(); keep = {}
for C in (.02, .05):
    w = fit_lr(X, y, C); keep[C] = (Y @ w[:-1] + w[-1]).astype(np.float64); f = []; v = w
    for k in range(5): a = fold != k; v = fit_lr(X[a], y[a], C, v); o = np.zeros(n); o[~a] = X[~a] @ v[:-1]; f.append(auc(o, ~a))
    print(f"C={C}: CV {np.mean(f):.6f} {np.round(f, 5)} | weights: sum {w[:-1].sum():.3f}, sizes {np.abs(w[:-1]).sum():.2f} | {time.time() - t0:.0f} s", flush=True)
top = pd.Series(fit_lr(X, y, .02)[:-1], index=[nk[i] for i in cols]).sort_values(); print("largest weights:", top.tail(9).round(3).to_dict(), "\nmost negative:", top.head(5).round(3).to_dict())
t = keep[.02]; s = pd.DataFrame({"id": TID, "attrition": 1 / (1 + np.exp(-t))}); assert len(s) == 299867 and s.attrition.between(0, 1).all() and s.id.is_unique; s.to_csv(R + "subs/06_clean74.csv", index=False)
for f in ("03_stack46", "04_stack100", "05_stack100_tokens"): q = pd.read_csv(R + f"subs/{f}.csv"); assert (q.id == TID).all(); print("rank correlation with", f, "%.6f" % spearmanr(q.attrition, t)[0])
print("C .02 against .05: %.6f" % spearmanr(keep[.02], keep[.05])[0], "| mean prediction %.4f" % s.attrition.mean())
