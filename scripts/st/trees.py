"""Boosted trees on the raw columns + closeness to the original rows + (optional) surprise of a label-free network. One fold or all; margins saved.
usage: trees.py tag feature_sets folds depth rounds   e.g. trees.py a raw,parzen 0 4 1500"""
import os, sys, json, time; T = int(os.environ.get("THREADS", "6")); os.environ["OMP_NUM_THREADS"] = str(T)
import numpy as np, pandas as pd, xgboost as xgb
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"; tag, sets, folds, depth, rounds = sys.argv[1], sys.argv[2].split(","), [int(v) for v in sys.argv[3].split(",")], int(sys.argv[4]), int(sys.argv[5]); t0 = time.time()
z = np.load(R + "st/base.npz"); y, fold = z["y"], z["fold"]; n = len(y); parts, names = [], []
if "raw" in sets:
    d = pd.concat([pd.read_csv(R + "data/train.csv"), pd.read_csv(R + "data/test.csv")], ignore_index=True); F = [c for c in d.columns if c not in ("id", "attrition")]; parts.append(np.stack([(d[c] if d[c].dtype.kind in "if" else d[c].astype(str).astype("category").cat.codes).to_numpy(np.float32) for c in F], 1)); names += F; del d
if "parzen" in sets: parts.append(np.load(R + "st/parzen.npy")); names += json.load(open(R + "st/parzen.json"))
if "nll" in sets:
    q = np.load(R + "nll/free_pc.npz"); a = q["nll"].astype(np.float32); f = q["field"]; parts += [a, np.stack([a[:, f == j].sum(1) for j in range(27)], 1), a.sum(1, keepdims=True), q["exp"]]; names += [f"nll{i}" for i in range(a.shape[1])] + [f"nllcol{j}" for j in range(27)] + ["nll"] + [f"exp{i}" for i in range(q["exp"].shape[1])]
if "gap" in sets:                                                   # value minus the value expected from the columns before it
    q = np.load(R + "nll/free_pc.npz"); first = np.where(q["isnum"])[0]; col = q["field"][first]; raw = parts[0]; parts.append(np.stack([raw[:, c] - q["exp"][:, i] for i, c in enumerate(col)], 1)); names += [f"gap:{F[c]}" for c in col]
X = np.hstack(parts); del parts; print(X.shape, "%.0f s" % (time.time() - t0), flush=True)
par = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", nthread=T, max_bin=256, max_depth=depth, learning_rate=.05, subsample=.8, colsample_bytree=.4, min_child_weight=float(os.environ.get("MCW", "50")), reg_lambda=float(os.environ.get("L2", "10")), seed=int(os.environ.get("SEED", "1")))
par["learning_rate"], par["colsample_bytree"] = float(os.environ.get("LR", ".05")), float(os.environ.get("COL", ".4"))
out, tst = np.zeros(n, np.float32), np.zeros(len(X) - n, np.float32); dt = xgb.DMatrix(X[n:]) if len(folds) == 5 else None
def auc(t, s): r = pd.Series(s).rank().to_numpy(); p = t.sum(); return (r[t > 0].sum() - p * (p + 1) / 2) / (p * (len(t) - p))
for k in folds:
    a, b = np.where(fold != k)[0], np.where(fold == k)[0]; da = xgb.QuantileDMatrix(X[a], y[a], max_bin=256); db = xgb.DMatrix(X[b], y[b]); log = {}
    m = xgb.train(par, da, rounds, evals=[(db, "v")], evals_result=log, verbose_eval=False); c = np.array(log["v"]["auc"]); out[b] = m.predict(db, output_margin=True)
    if dt is not None: tst += m.predict(dt, output_margin=True) / 5
    print(f"{tag} fold {k}: AUC {auc(y[b], out[b]):.6f} | curve", {r: round(c[r - 1], 5) for r in range(rounds // 5, rounds + 1, rounds // 5)}, "| best", int(c.argmax()) + 1, f"{c.max():.6f} | {time.time() - t0:.0f} s", flush=True)
g = pd.Series(m.get_score(importance_type="total_gain")); g.index = [names[int(i[1:])] for i in g.index]; print("top gain:", (g / g.sum()).sort_values(ascending=False).head(14).round(3).to_dict())
np.savez(R + f"st/trees_{tag}.npz", oof=out, test=tst, folds=np.array(folds))
