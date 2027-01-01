"""Do new models help the clean stack of 74? Same test for all: weights from 4 base folds, scored on the 5th, plus the gain expected on the test rows."""
from clean import *
BASE = SETS["+ giraffe trees"]
def two(o, t=None):
    """one new member -> standardised inside each base fold; test column on the train scale (mean of the folds' means and spreads)"""
    o = np.asarray(o, np.float64); out = np.empty(n, np.float32); mu, sd = np.array([o[fold == k].mean() for k in range(5)]), np.array([o[fold == k].std() for k in range(5)])
    for k in range(5): q = fold == k; out[q] = (o[q] - mu[k]) / sd[k]
    out = np.nan_to_num(out); return out, None if t is None else ((np.asarray(t, np.float64) - mu.mean()) / sd.mean()).astype(np.float32)
def compare(new, C=.02, folds=range(5), base=BASE, inside=None):
    """new: dict name -> (oof, test) already standardised, or a list of such pairs. inside: base fold on which all weights AND scores are computed (for models trained on one fold only)"""
    t0 = time.time(); X0 = np.asarray(A[:, base]); out = {}
    if inside is not None:
        r = np.where(fold == inside)[0]; X0 = X0[r]; t = y[r]; yb = t > 0
        def au(s, q): v = pd.Series(s[q]).rank().to_numpy(); p = yb[q].sum(); return (v[yb[q]].sum() - p * (p + 1) / 2) / (p * (q.sum() - p))
        for tag, cols in [("base", [])] + [(k, v if isinstance(v, list) else [v]) for k, v in new.items()]:
            X = np.hstack([X0] + [np.asarray(c[0], np.float32)[r][:, None] for c in cols]); f = []
            for seed in range(4):
                g = np.random.default_rng(seed).integers(0, 5, len(r)); w = None
                for k in range(5): a = g != k; w = fit_lr(X[a], t[a], C, w); f.append(au(X @ w[:-1], ~a))
            out[tag] = np.array(f).reshape(4, 5).mean(1)
        for k in out: print(f"{k:<34} inside fold {inside}: AUC {out[k].mean():.6f} | gain x1e-5 {((out[k] - out['base']) * 1e5).mean():+.1f} per split {((out[k] - out['base']) * 1e5).round(1).tolist()}", flush=True)
        return out
    gm = np.random.default_rng(7).integers(0, 5, m); Y0 = np.asarray(B[:, base]); ref = None
    for tag, cols in [("base", [])] + [(k, v if isinstance(v, list) else [v]) for k, v in new.items()]:
        X = np.hstack([X0] + [np.asarray(c[0], np.float32)[:, None] for c in cols]); Y = np.hstack([Y0] + [np.asarray(c[1], np.float32)[:, None] for c in cols]); w, res = None, []
        for k in folds: a = fold != k; w = fit_lr(X[a], y[a], C, w); o = np.zeros(n); o[~a] = X[~a] @ w[:-1]; e, h = score(w, X[~a], y[~a].astype(np.float64), Y[gm == k]); res.append((auc(o, ~a), e, h))
        ref = ref or res; d = np.array([p[0] - q[0] for p, q in zip(res, ref)]) * 1e5; G = np.mean([(np.mean(p[1] - q[1]) - np.mean(p[2] - q[2])) * 1e5 for p, q in zip(res, ref)]); se = np.sqrt(np.mean([np.var(p[1] - q[1]) / len(p[1]) + np.var(p[2] - q[2]) / len(p[2]) for p, q in zip(res, ref)]) / len(res)) * 1e5; out[tag] = np.array([p[0] for p in res])
        print(f"{tag:<34}{X.shape[1]:>4} | CV {out[tag].mean():.6f} gain x1e-5 {d.mean():+5.1f} {d.round(0).astype(int).tolist()} | expected on test {G:+5.1f} ± {se:.1f} [{time.time() - t0:.0f} s]", flush=True)
    return out
def submission(name, cols, C=.02, base=BASE):
    from scipy.stats import spearmanr
    X = np.hstack([np.asarray(A[:, base])] + [np.asarray(c[0], np.float32)[:, None] for c in cols]); Y = np.hstack([np.asarray(B[:, base])] + [np.asarray(c[1], np.float32)[:, None] for c in cols]); w = fit_lr(X, y, C); t = (Y @ w[:-1] + w[-1]).astype(np.float64)
    s = pd.DataFrame({"id": TID, "attrition": 1 / (1 + np.exp(-t))}); assert len(s) == 299867 and s.attrition.between(0, 1).all() and s.id.is_unique; s.to_csv(R + f"subs/{name}.csv", index=False)
    print("weights of the new members", w[len(base):-1].round(3).tolist(), "| mean prediction %.4f" % s.attrition.mean(), {f[:2]: round(float(spearmanr(pd.read_csv(R + "subs/" + f).attrition, t)[0]), 6) for f in sorted(os.listdir(R + "subs")) if f.endswith(".csv") and not f.startswith(name)})
if __name__ == "__main__":
    # sanity check: one member taken out of the stack and added again must give the full stack
    v = nk.index("vedant:gpt2"); compare({"vedant again": (np.asarray(A[:, v]), np.asarray(B[:, v]))}, base=[i for i in BASE if i != v], folds=[0, 1])
