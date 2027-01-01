import nbformat as nf
M,C=nf.v4.new_markdown_cell,nf.v4.new_code_cell
cells=[M('''# S6E12 · Employee attrition · Baselines
Binary target, 28 columns, metric ROC AUC. Folds: `StratifiedKFold(5, shuffle=True, random_state=42)`, the split used by the public prediction files, so they can be compared later.

1. Is the test like the train? 2. Each column alone 3. A points model 4. Boosting 5. Stack and submission'''),
C('''import os, time
os.environ["OMP_NUM_THREADS"] = "8"
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as auc
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder

T0 = time.time()
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
y = (train["attrition"] == "Yes").astype(int).to_numpy()
COLS = [c for c in test if c != "id"]
CAT = [c for c in COLS if not pd.api.types.is_numeric_dtype(train[c]) or train[c].dtype == bool]
NUM = [c for c in COLS if c not in CAT]
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=42).split(train, y))
OOF, TEST = {}, {}
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
print(train.shape, test.shape, "| share of Yes", y.mean().round(4), "| text columns", len(CAT))'''),
M('## 1 · Is the test like the train?\nA model tries to tell train rows from test rows. AUC 0.5: no difference, so CV can be trusted.'),
C('''both = pd.concat([train[COLS], test[COLS]], ignore_index=True)
for c in CAT:
    both[c] = both[c].astype(str).astype("category").cat.codes
which = np.r_[np.zeros(len(train)), np.ones(len(test))]
rows = np.random.default_rng(0).permutation(len(both))[:300_000]
a, b = rows[:200_000], rows[200_000:]
m = xgb.XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.1, n_jobs=8).fit(both.iloc[a], which[a])
print("train against test, AUC:", round(auc(which[b], m.predict_proba(both.iloc[b])[:, 1]), 4))
X, XT = both.iloc[:len(train)].reset_index(drop=True), both.iloc[len(train):].reset_index(drop=True)'''),
M('## 2 · Each column alone'),
C('''r = {c: train.groupby(c)["attrition"].transform(lambda s: (s == "Yes").mean()) if train[c].nunique() < 400 else train[c] for c in COLS}
one = pd.Series({c: max(auc(y, v), 1 - auc(y, v)) for c, v in r.items()}).sort_values(ascending=False)
print(one.round(4).to_string())'''),
M('## 3 · A points model\nEvery value of every column gets its own points, a logistic regression adds them up (as in Penalty Kick). Income is cut into 60 groups.'),
C('''def table(frame):
    out = frame[COLS].copy()
    out["monthly_income"] = np.searchsorted(CUTS, out["monthly_income"])
    return out.astype(str)

CUTS = np.quantile(train["monthly_income"], np.linspace(0, 1, 61)[1:-1])
enc = OneHotEncoder(min_frequency=100, handle_unknown="infrequent_if_exist", dtype=np.float32).fit(table(train))
H, HT = enc.transform(table(train)).tocsr(), enc.transform(table(test)).tocsr()
p, t = np.zeros(len(y)), np.zeros(len(test))
for k, (a, b) in enumerate(FOLDS):
    m = LogisticRegression(C=0.05, max_iter=300).fit(H[a], y[a])
    p[b], t = m.decision_function(H[b]), t + m.decision_function(HT) / 5
    print(f"fold {k}: {auc(y[b], p[b]):.5f} | {time.time() - T0:.0f} s", flush=True)
OOF["points"], TEST["points"] = p, t
print(f"points model, {H.shape[1]} values: {auc(y, p):.5f}")'''),
M('## 4 · Boosting\n`stumps` uses one column per tree (no interactions). `trees` can combine columns: the gap shows how much interactions matter. The number of rounds is read on fold 0.'),
C('''def boost(name, rounds, **extra):
    par = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", nthread=8, max_bin=512, subsample=0.8, min_child_weight=50, reg_lambda=5, seed=0, **extra)
    p, t, best = np.zeros(len(y)), np.zeros(len(test)), None
    dt = xgb.DMatrix(XT)
    for k, (a, b) in enumerate(FOLDS):
        da, db, log = xgb.QuantileDMatrix(X.iloc[a], y[a], max_bin=512), None, {}
        db = xgb.DMatrix(X.iloc[b], y[b])
        m = xgb.train(par, da, best or rounds, evals=[(db, "valid")] if k == 0 else [], evals_result=log, verbose_eval=False)
        if k == 0:
            curve = np.array(log["valid"]["auc"])
            best = int(curve.argmax()) + 1
            print(name, "fold 0 curve:", {r: round(curve[r - 1], 5) for r in range(200, rounds + 1, 200)}, "| rounds kept", best, flush=True)
        p[b] = m.predict(db, output_margin=True, iteration_range=(0, best))
        t += m.predict(dt, output_margin=True, iteration_range=(0, best)) / 5
        print(f"{name} fold {k}: {auc(y[b], p[b]):.5f} | {time.time() - T0:.0f} s", flush=True)
    OOF[name], TEST[name] = p, t
    print(f"{name}: {auc(y, p):.5f}")

boost("stumps", 2000, max_depth=1, learning_rate=0.2, colsample_bytree=0.5)'''),
C('boost("trees", 1600, max_depth=4, learning_rate=0.04, colsample_bytree=0.4)'),
M('## 5 · Stack and submission\nA logistic regression on the three models, scored on folds it was not fitted on.'),
C('''names = list(OOF)
A, B = np.column_stack([OOF[n] for n in names]), np.column_stack([TEST[n] for n in names])
s = np.zeros(len(y))
for a, b in StratifiedKFold(5, shuffle=True, random_state=7).split(A, y):
    s[b] = LogisticRegression(C=1.0).fit(A[a], y[a]).decision_function(A[b])
final = LogisticRegression(C=1.0).fit(A, y)
print({n: round(auc(y, OOF[n]), 5) for n in names}, "| stack", round(auc(y, s), 5), "| weights", dict(zip(names, final.coef_[0].round(3))))
per_fold = np.array([[auc(y[b], v[b]) for _, b in FOLDS] for v in (*OOF.values(), s)])
print("stack minus trees, per fold:", (per_fold[-1] - per_fold[names.index("trees")]).round(5))
rng = np.random.default_rng(0)
print("noise of one AUC on a public-sized part (60,000 rows):", np.std([auc(y[i], s[i]) for i in (rng.choice(len(y), 60_000, replace=False) for _ in range(60))]).round(5))
np.savez_compressed("oof/01_baselines.npz", **{f"oof_{n}": OOF[n] for n in names}, **{f"test_{n}": TEST[n] for n in names})
out = pd.DataFrame({"id": test["id"], "attrition": final.predict_proba(B)[:, 1]})
sample = pd.read_csv("data/sample_submission.csv")
assert (out["id"] == sample["id"]).all() and out["attrition"].notna().all()
out.to_csv("subs/01_stack.csv", index=False)
print(f"saved | {time.time() - T0:.0f} s")''')]
nb=nf.v4.new_notebook(cells=cells);nb.metadata.kernelspec=dict(name='python3',display_name='Python 3',language='python');nf.write(nb,'01_baselines.ipynb')
