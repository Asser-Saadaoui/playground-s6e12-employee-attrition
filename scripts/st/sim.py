"""Labelled test of the correction. 'Train' rows see ONE seed of each network, 'test' rows the mean of the OTHER seeds (as in the competition: one fold model against the mean of the fold models)."""
from corr import *
t0 = time.time(); names = json.load(open(R + "st/names.json")); O = np.load(R + "st/O2.npy", mmap_mode="r"); ix = {k: i for i, k in enumerate(names)}
a = pd.read_csv(R + "bank/next2060_s6e12-next2060-oof/oof.csv"); lg = lambda v: np.log(np.clip(v, 1e-6, 1 - 1e-6) / (1 - np.clip(v, 1e-6, 1 - 1e-6)))
def st5(o):
    out = np.empty(n)
    for k in range(5): q = fold == k; out[q] = (o[q] - o[q].mean()) / o[q].std()
    return out
FAM = {"jin_e10": [O[:, ix["jinusun:" + k]] for k in ("gen_tf", "gen_tf_s1", "gen_tf_s2", "gen_tf_s3")], "gpj_e20": [O[:, ix[f"goodpjw2008:gtf_e20_s1{k}"]] for k in (1, 2, 3, 4)], "mam_e20": [O[:, ix[f"mamarin:gen_tf_d256_e20_{k}"]] for k in "abc"], "rmlp": [st5(lg(a[f"realmlp_s{k}"].to_numpy(float))) for k in range(42, 47)], "rmlp1": [st5(lg(a[f"realmlp_dec1_s{k}"].to_numpy(float))) for k in range(42, 47)], "gpj_tok": [O[:, ix["goodpjw2008:" + k]] for k in ("realmlp_tok", "realmlp_tok_s1")], "gpj_big": [O[:, ix[f"goodpjw2008:gtf_big_s2{k}"]] for k in (1, 2)]}
stable = [k for k in names if any(s in k for s in ("xgb", "lgb", "glm", "gam", "ebm", "catboost", "ours", "hierboost", "tabm")) and not any(s in k for s in ("next2060:glmboost", "tok")) or k == "next2060:glmboost_pair"]
S = np.asarray(O[:, [ix[k] for k in stable]], np.float64); A = np.column_stack([S] + [f[0] for f in FAM.values()]); B = np.column_stack([S] + [np.mean(f[1:], 0) for f in FAM.values()]); src = np.array(["stable"] * len(stable) + list(FAM)); p = A.shape[1]; print(len(stable), "stable members +", len(FAM), "network families", "%.0f s" % (time.time() - t0), flush=True)
def fixed(w, c0, A, B, src):
    z, zt = A @ w + c0, B @ w + c0; q, qt = 1 / (1 + np.exp(-z)), 1 / (1 + np.exp(-zt)); s, st = q * (1 - q), qt * (1 - qt); _, inf = noise(A, B, w, src, s, st); u = inf["u"] - inf["be"] * (w @ inf["u"]) / (w @ inf["be"])
    SS = st.sum(); mu = (B * st[:, None]).sum(0) / SS; zb = (st * zt).sum() / SS; bt = ((B - mu) * (st * (zt - zb))[:, None]).sum(0) / (st * (zt - zb) ** 2).sum(); D = B - mu - np.outer(zt - zb, bt); Ht = (D * st[:, None]).T @ D / len(B); e, V = np.linalg.eigh(Ht); g = V.T @ (s.mean() * u); out = {}
    for lam in (1e-6, 1e-5, 1e-4, 1e-3): dl = V @ (g / (e + lam)); out[lam] = (w * (1 - bt @ dl) + dl, (g ** 2 / (e + lam)).sum() - .5 * (e * (g / (e + lam)) ** 2).sum())
    return out
g = splits(11); res = []
for k in range(5):
    tr, te = g != k, g == k; w = fit_lr(A[tr].astype(np.float32), y[tr], .02); wo = fit_lr(B[tr].astype(np.float32), y[tr], .02); f = lambda v, X: auc(X @ v, te_)
    yt = YB[te]
    def au(sc): o = np.argsort(sc); q = yt[o]; P = q.sum(); return (np.nonzero(q)[0].astype(float).sum() + P - P * (P + 1) / 2) / (P * (len(q) - P))
    base = au(B[te] @ w[:-1]); r = dict(part=k, one_seed=au(A[te] @ w[:-1]), naive=base, oracle=au(B[te] @ wo[:-1])); F_ = fixed(w[:-1], w[-1], A[tr], B[te], src)
    for lam, (v, pred) in F_.items(): r[f"fix {lam:.0e}"] = au(B[te] @ v); r[f"pred {lam:.0e}"] = pred
    res.append(r); print({a_: (round((b_ - base) * 1e5, 2) if a_ not in ("part", "naive") and not a_.startswith("pred") else (round(b_ * 1e5, 2) if a_.startswith("pred") else round(b_, 6))) for a_, b_ in r.items()}, "%.0f s" % (time.time() - t0), flush=True)
d = pd.DataFrame(res); print("\nmean gain over the naive weights, 1e-5 AUC:"); print({c: (round(((d[c] - d.naive).mean()) * 1e5, 2), "sd over parts", round((d[c] - d.naive).std() * 1e5, 2)) for c in d if c.startswith("fix") or c in ("oracle", "one_seed")}); print("predicted, 1e-5 nats:", {c: round(d[c].mean() * 1e5, 2) for c in d if c.startswith("pred")})
i = [len(stable) + j for j in range(len(FAM))]; print("weights of the networks: naive", dict(zip(FAM, w[i].round(2))), "| corrected", dict(zip(FAM, F_[1e-4][0][i].round(2))), "| oracle", dict(zip(FAM, wo[i].round(2))))
