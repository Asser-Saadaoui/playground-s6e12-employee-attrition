"""Boosted trees on the raw columns + the surprise of every value from the fill-in transformer (Kaggle GPU, 28 December). Five folds at once, the table is shared in memory.
python trees_sur.py tag sets rounds   sets: raw,sur,mean,gap"""
import os, sys, time, json
os.environ["OMP_NUM_THREADS"] = "3"
import numpy as np, pandas as pd, multiprocessing as mp
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"; tag, sets, rounds = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3]); t0 = time.time()
z = np.load(R + "st/base.npz"); y, fold = z["y"], z["fold"]; n = len(y); parts, names = [], []
d = pd.concat([pd.read_csv(R + "data/train.csv"), pd.read_csv(R + "data/test.csv")], ignore_index=True); F = [c for c in d.columns if c not in ("id", "attrition")]
raw = np.stack([(d[c] if d[c].dtype.kind in "if" else d[c].astype(str).astype("category").cat.codes).to_numpy(np.float32) for c in F], 1); del d
q = np.load(R + "seq/out_sur/surprise.npz"); field, col = q["field"], [str(c) for c in q["columns"]]; lp = q["logp"].astype(np.float32); me = q["mean"]; num = [col[field[j]] for j in q["numeric"]]
if "raw" in sets: parts.append(raw); names += F
if "sur" in sets: parts += [lp, np.stack([lp[:, field == j].sum(1) for j in range(len(col))], 1), lp.sum(1, keepdims=True)]; names += [f"token{i}:{col[field[i]]}" for i in range(lp.shape[1])] + [f"surprise:{c}" for c in col] + ["surprise of the row"]
if "mean" in sets: parts.append(me); names += [f"expected:{c}" for c in num]
if "gap" in sets: parts.append(np.stack([raw[:, F.index(c)] - me[:, i] for i, c in enumerate(num)], 1)); names += [f"gap:{c}" for c in num]
X = np.hstack(parts).astype(np.float32); del parts, lp, me, raw, q
def auc(t, s): r = pd.Series(s).rank().to_numpy(); p = t.sum(); return (r[t > 0].sum() - p * (p + 1) / 2) / (p * (len(t) - p))
def one(k):
    import xgboost as xgb
    a, b = np.where(fold != k)[0], np.where(fold == k)[0]; par = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", nthread=3, max_bin=256, max_depth=4, learning_rate=.05, subsample=.8, colsample_bytree=.4, min_child_weight=50, reg_lambda=10, seed=1)
    da = xgb.QuantileDMatrix(X[a], y[a], max_bin=256); db = xgb.QuantileDMatrix(X[b], y[b], ref=da); log = {}
    m = xgb.train(par, da, rounds, evals=[(db, "v")], evals_result=log, verbose_eval=False); c = np.array(log["v"]["auc"]); o = m.predict(db, output_margin=True); t = m.inplace_predict(X[n:], predict_type="margin")
    g = m.get_score(importance_type="total_gain"); print(f"{tag} fold {k}: AUC {auc(y[b], o):.6f} | best round {int(c.argmax()) + 1}: {c.max():.6f} | {time.time() - t0:.0f} s", flush=True); return k, o, t, g
if __name__ == "__main__":
    print(X.shape, f"{X.nbytes / 1e6:.0f} MB, {time.time() - t0:.0f} s", flush=True)
    with mp.get_context("fork").Pool(5) as pool: res = pool.map(one, range(5))
    oof, test, G = np.zeros(n, np.float32), np.zeros(len(X) - n, np.float32), pd.Series(0., names)
    for k, o, t, g in res:
        oof[fold == k] = o; test += t / 5
        for i, v in g.items(): G.iloc[int(i[1:])] += v
    print(f"{tag}: mean of folds {np.mean([auc(y[fold == k], oof[fold == k]) for k in range(5)]):.6f} | share of the gain by set:", {s: round(float(G[[x for x in names if x.startswith(p)]].sum() / G.sum()), 3) for s, p in (("tokens", "token"), ("surprise", "surprise"), ("expected", "expected"), ("gap", "gap"))}, "| top:", (G / G.sum()).sort_values(ascending=False).head(12).round(3).to_dict(), f"| {time.time() - t0:.0f} s"); np.savez(R + f"st/trees_{tag}.npz", oof=oof, test=test)
