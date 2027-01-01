"""First-level members only. CV on whole base folds + expected test gain (labels from the held-out train fold, spread from held-out test rows, aligned columns)."""
from cross import *
A = np.load(R + "st/AX.npy", mmap_mode="r"); B = np.load(R + "st/BX.npy", mmap_mode="r"); nk, sk = json.load(open(R + "st/ax.json")); ix = {k: i for i, k in enumerate(nk)}
src = lambda *s: [i for i in range(len(nk)) if sk[i] in s and not nk[i].startswith("tok")]; has = lambda *w: [i for i in range(len(nk)) if any(v in nk[i] for v in w)]
b46 = src("ours", "mamarin", "dimitrios", "vedant"); nx = [i for i in src("next2060", "yekenot") if "fixed_bag4" not in nk[i]]; sa = [i for i in src("samet") if "fo10" not in nk[i] and "fieldllr" not in nk[i]]; fl = [ix["samet:fieldllr_lr"]]; od = has("samet:fo10_csv", "samet:fo10_rev", "samet:fo10_perm", "samet:fo10_driver")
gt = has("giraffe_k34", "giraffe_k52", "giraffe_k50", "pure_hier"); gg = has("hybgen1m_fieldllr", "discft_fieldllr", "adacausal10_fieldllr", "recgen_fieldllr"); gg = [i for i in gg if "surp" not in nk[i]]; jg = src("jinusun", "goodpjw2008"); jgn = [i for i in jg if any(v in nk[i] for v in ("gen_tf", "gtf", "toktf"))]; jgt = [i for i in jg if i not in jgn]
SETS = {"46 (submitted: 03)": b46, "+ next2060, yekenot": b46 + nx, "+ samet first level": b46 + nx + sa, "+ samet orders": b46 + nx + sa + od, "+ samet fieldllr": b46 + nx + sa + fl, "+ giraffe trees": b46 + nx + sa + fl + gt, "+ giraffe networks": b46 + nx + sa + fl + gt + gg, "+ jin/gpj networks": b46 + nx + sa + fl + gt + gg + jgn, "+ jin/gpj trees": b46 + nx + sa + fl + gt + gg + jgn + jgt}
if __name__ == "__main__":
    import sys; t0 = time.time(); keys = list(SETS); C = float(sys.argv[2]); gm = np.random.default_rng(7).integers(0, 5, m)
    for j in [0] + [int(v) for v in sys.argv[1].split(",")]:
        X, Y = np.asarray(A[:, SETS[keys[j]]]), np.asarray(B[:, SETS[keys[j]]]); w = None; out = []
        for k in range(5):
            a = fold != k; w = fit_lr(X[a], y[a], C, w); o = np.zeros(n); o[~a] = X[~a] @ w[:-1]; e, h = score(w, X[~a], y[~a].astype(np.float64), Y[gm == k]); out.append((auc(o, ~a), e, h))
        if j == 0: base = out
        G = [(np.mean(p[1] - q[1]) - np.mean(p[2] - q[2])) * 1e5 for p, q in zip(out, base)]; se = np.sqrt(np.mean([np.var(p[1] - q[1]) / len(p[1]) + np.var(p[2] - q[2]) / len(p[2]) for p, q in zip(out, base)]) / 5) * 1e5; f = np.array([p[0] for p in out]); d = (f - np.array([q[0] for q in base])) * 1e5
        if j or sys.argv[1].startswith("1"): print(f"{j} C={C:<5} {keys[j]:<24}{X.shape[1]:>4} | CV {f.mean():.6f} gain {d.mean():+5.1f} {str(d.round(0).astype(int).tolist()):<24} | expected on test {np.mean(G):+6.1f} ± {se:.1f}  [{time.time() - t0:.0f} s]", flush=True)
