"""Does fit_lr stop before it has converged? Compare the default with a strict tolerance, cold and warm start."""
from gate13 import *; X = np.asarray(X0); t0 = time.time()
def cv(**kw):
    warm = kw.pop("warm", True); w = None; f = []; W = []
    for k in range(5): a = fold != k; w = fit_lr(X[a], y[a], kw.get("C", .01), w if warm else None, **{q: v for q, v in kw.items() if q != "C"}); f.append(auc_(X[~a] @ w[:-1], y[~a])); W.append(w[:-1])
    return np.array(f), np.array(W)
b, W0 = cv(); print("default, warm start  %.6f" % b.mean(), f"[{time.time() - t0:.0f} s]", flush=True)
for tag, kw in {"default, cold start": dict(warm=False), "strict tol, cold": dict(warm=False, tol=1e-9, iters=60), "strict tol, warm": dict(tol=1e-9, iters=60), "strict, C=.03": dict(C=.03, tol=1e-9, iters=60), "strict, C=.003": dict(C=.003, tol=1e-9, iters=60)}.items():
    f, W = cv(**kw); print(f"{tag:<20} {f.mean():.6f} {((f - b) * 1e5).round(2).tolist()} | weights differ by at most {np.abs(W - W0).max():.4f} [{time.time() - t0:.0f} s]", flush=True)
