import nbformat as nf
M,C=nf.v4.new_markdown_cell,nf.v4.new_code_cell
cells=[M('''# S6E12 · Stack of our models and public predictions
All files use the same five folds. Credits, all shared publicly on Kaggle:

| Source | Models | Licence |
|---|---|---|
| Georgy Mamarin, bank of 16 (with recipes by goodpjw2008, chovyxu, jinusun) | trees, GA2M, RealMLP, generative transformers | Apache 2.0 |
| Dimitrios Tsiakoulias | trees, neural nets, fixed-order transformers and GRU / LSTM | CC0 |
| jinusun | generative transformers | CC0 |
| goodpjw2008 | trees, GAM boosting, generative transformers | CC0 |
| Vedant (vedant26s), recipe by Chris Deotte | GPT-2, fixed column order | CC BY 4.0 |
| Ours | points model, stumps, trees | |'''),
C('''import glob, os, time, warnings
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "8"
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as auc
from sklearn.model_selection import StratifiedKFold

T0 = time.time()
train, test = pd.read_csv("data/train.csv", usecols=["id", "attrition"]), pd.read_csv("data/test.csv", usecols=["id"])
y = (train["attrition"] == "Yes").to_numpy().astype(int)
fold = np.zeros(len(y), int)
for k, (_, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
    fold[b] = k
O, T, FROM = {}, {}, {}

def add(source, name, o, t):
    """Log-odds, float32. Probabilities are converted, scores stay as they are."""
    o, t = np.asarray(o, float).ravel(), np.asarray(t, float).ravel()
    assert len(o) == len(y) and len(t) == len(test) and np.isfinite(o).all() and np.isfinite(t).all(), name
    if min(o.min(), t.min()) >= 0 and max(o.max(), t.max()) <= 1:
        o, t = (np.log(np.clip(v, 1e-6, 1 - 1e-6) / (1 - np.clip(v, 1e-6, 1 - 1e-6))) for v in (o, t))
    O[f"{source}:{name}"], T[f"{source}:{name}"], FROM[f"{source}:{name}"] = o.astype(np.float32), t.astype(np.float32), source

z = np.load("oof/01_baselines.npz")
for n in ("points", "stumps", "trees"):
    add("ours", n, z["oof_" + n], z["test_" + n])
a, b = pd.read_parquet("bank/oof.parquet"), pd.read_parquet("bank/test.parquet")
assert (a["fold"] == fold).all() and (a["id"] == train["id"]).all() and (b["id"] == test["id"]).all()
for n in b.columns.drop("id"):
    add("mamarin", n, a[n], b[n])
a, b = (pd.read_parquet(f"bank/dimitriostsiakoulias/{p}_predictions.parquet") for p in ("oof", "test"))
assert (a["fold"] == fold).all() and (a["id"] == train["id"]).all() and (b["id"] == test["id"]).all()
for n in b.columns.drop("id"):
    add("dimitrios", n, a[n], b[n])
a, b = (pd.read_parquet(f"bank/vedant26s/gpt2_{p}.parquet") for p in ("oof", "test"))
assert (a["fold"] == fold).all()
add("vedant", "gpt2", a["gpt2_llr"], b["gpt2_llr"])
for source in ("jinusun", "goodpjw2008"):
    for f in sorted(glob.glob(f"bank/{source}/*_oof.npy")):
        g = f.replace("_oof.npy", "_test.npy")
        if os.path.exists(g):
            add(source, os.path.basename(f)[:-8], np.load(f, allow_pickle=False), np.load(g, allow_pickle=False))
print(pd.Series(FROM).value_counts().to_string(), f"\\n{len(O)} models | {time.time() - T0:.0f} s")'''),
M('''## 1 · Checks on every file
- **AUC in each fold.** A file made with other folds shows no error here, so the authors' word is needed for goodpjw2008 and jinusun.
- **Spread on train against test.** A model that has seen the train labels is more sure on train than on test.
- **Copies.** Two files with almost the same order count once.'''),
C('''rows = []
for n in O:
    f = [auc(y[fold == k], O[n][fold == k]) for k in range(5)]
    rows.append(dict(model=n, auc=np.mean(f), worst_fold=min(f), spread_train_vs_test=np.std(O[n]) / np.std(T[n]), mean_shift=O[n].mean() - T[n].mean()))
info = pd.DataFrame(rows).set_index("model").sort_values("auc", ascending=False)
print(info.round(5).to_string())
R = np.column_stack([rankdata(O[n][::7]) for n in info.index])
cor = np.corrcoef(R.T)
copies = [info.index[i] for i in range(len(info)) if (cor[i, :i] > 0.99995).any()]
print("dropped as copies:", copies)'''),
M('''## 2 · Add one source at a time
Logistic regression on the log-odds, standardised inside each fold. It is scored on another split (seed 7), on rows it was not fitted on. A source is useful if it helps in all five parts.'''),
C('''KEEP = [n for n in O if n not in copies]
S = {n: np.empty(len(y), np.float32) for n in KEEP}
for n in KEEP:
    for k in range(5):
        r = fold == k
        S[n][r] = (O[n][r] - O[n][r].mean()) / O[n][r].std()

def stack(names, C=0.02, seed=7):
    A, p, f = np.column_stack([S[n] for n in names]).astype(float), np.zeros(len(y)), []
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(A, y):
        p[b] = LogisticRegression(C=C, solver="newton-cholesky").fit(A[a], y[a]).decision_function(A[b])
        f.append(auc(y[b], p[b]))
    return p, np.array(f)

names, before, RESULT = [], None, {}
for source in ("ours", "mamarin", "dimitrios", "vedant", "jinusun", "goodpjw2008"):
    names = names + [n for n in KEEP if FROM[n] == source]
    p, f = stack(names)
    RESULT[source] = (list(names), p, f)
    print(f"+ {source:<12} {len(names):>3} models | CV {auc(y, p):.6f} | gain per part (x 1e-5) {'' if before is None else ((f - before) * 1e5).round(1)} | {time.time() - T0:.0f} s", flush=True)
    before = f'''),
M('## 3 · How strong a penalty, and does each source still matter?'),
C('''full, before = RESULT["vedant"][0], RESULT["vedant"][2]          # the sources that help in all five parts
for c in (0.0005, 0.002, 0.1):
    p, f = stack(full, C=c)
    print(f"C = {c}: CV {auc(y, p):.6f} | {time.time() - T0:.0f} s", flush=True)
for source in ("ours", "mamarin", "dimitrios"):
    p, f = stack([n for n in full if FROM[n] != source])
    print(f"without {source:<10} loss per part (x 1e-5) {((before - f) * 1e5).round(1)} | {time.time() - T0:.0f} s", flush=True)'''),
M('## 4 · Submission'),
C('''A = np.column_stack([S[n] for n in full]).astype(float)
B = np.column_stack([(T[n] - T[n].mean()) / T[n].std() for n in full]).astype(float)
m = LogisticRegression(C=0.02, solver="newton-cholesky").fit(A, y)
q = m.predict_proba(B)[:, 1]
print("largest weights:", dict(sorted(zip(full, m.coef_[0].round(3)), key=lambda v: -abs(v[1]))[:10]))
pd.DataFrame({"id": test["id"], "attrition": q}).to_csv("subs/03_stack46.csv", index=False)
np.savez_compressed("oof/02_stack.npz", oof=RESULT["vedant"][1], test=q)
old = pd.read_csv("subs/02_public16_ours.csv")["attrition"]
print("order against file 02:", round(np.corrcoef(rankdata(old), rankdata(q))[0, 1], 5), f"| {time.time() - T0:.0f} s")''')]
nb=nf.v4.new_notebook(cells=cells);nb.metadata.kernelspec=dict(name='python3',display_name='Python 3',language='python');nf.write(nb,'02_stack.ipynb')
