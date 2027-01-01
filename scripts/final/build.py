"""Build the notebooks of the two final files.
python build.py          new notebooks without outputs (replaces finished ones)
python build.py text     change only the text cells of finished notebooks, keep the outputs
python build.py quick    test version with our saved models instead of training"""
import json, os, sys
import nbformat as nf
HERE = os.path.dirname(os.path.abspath(__file__)); QUICK = "quick" in sys.argv[1:]
M, C = nf.v4.new_markdown_cell, nf.v4.new_code_cell

MAMARIN = "catboost_raw xgb_d1_raw_lrstart xgb_d4_raw_lrstart xgb_d2_te_lrstart xgb_d2_pairkeys5 ebm_ga2m_30pairs xgb_d3_value_te xgb_d3_value_te_lrstart realmlp_tokens_gpjw realmlp_tokens_5seeds_exact gen_tf_d192_e10 gen_tf_d256_e10 gen_tf_d320_e10 gen_tf_d256_e20_a gen_tf_d256_e20_b gen_tf_d256_e20_c"
DIMITRIOS = "m001_lgbm_baseline m002_xgb_baseline m004_token_pair_glm m005_glm_init_lgbm m006_glm_feat_xgb m007_lgbm_mste_k3 m008_xgb_mste_k3 m009_lgbm_raw_hi_bin m010_catboost_b4_ctr m011_realmlp_b4_k3 m012_tabm_b4_k3 m013_catboost_zero_te_ctr m015_realmlp_b4_smooth m016_xgb_b4_bin4096_npt5 m018_r1b_causal m019_r1b_causal_rev m021_r1b_causal_csv_order m022_lgbm_b4_d2_bin4096 m027_xgb_b4_optuna m028_r1b_causal_perm4 m031_r1b_gru m034_r1b_lstm m035_r1b_causal_perm7 m037_r1b_fast_d192_ema m038_r1b_hybrid_rev_ema m039_r1b_hybrid_gru_ema"
SAMET = "gam_tok_c05 glmboost_lgb4 glmboost_xgb3 lgb3_val20 lgb3_val20_tok20 lgb3_val5_val200 rmlp_tok xgb3_val20_tok20"
SAMET10 = "fieldllr_lr fo10_csv fo10_driver fo10_mean fo10_perm fo10_rev"
GIRAFFE = "giraffe_adacausal10_drv_desc giraffe_adacausal10_fieldllr giraffe_adacausal10_mean giraffe_adacausal10_rev_csv giraffe_halnet_v2 giraffe_hybgen1m_discft_fieldllr giraffe_hybgen1m_discft_mean giraffe_hybgen1m_drv_desc giraffe_hybgen1m_fieldllr giraffe_hybgen1m_fieldllr_surp giraffe_hybgen1m_mean giraffe_hybgen1m_rev_csv giraffe_recgen_drv_desc giraffe_recgen_fieldllr giraffe_recgen_mean giraffe_recgen_rev_csv"
GIRAFFE10 = "giraffe_clean_glm94 giraffe_clean_reslgb43 giraffe_clean_reslgb94 giraffe_k34_lgb_hpvte_nll giraffe_k34_xgb_hpvte_nll giraffe_k50_cat_bpe_nll giraffe_k50_lgb_bpe_nll giraffe_k50_xgb_bpe_nll giraffe_k52_lgb_parzen_knn giraffe_k52_xgb_parzen_knn giraffe_pure_hierboost_cat4 giraffe_pure_hierboost_lgb4 giraffe_pure_hierboost_xgb3 giraffe_pure_hierglm"
JINUSUN = "gen_tf_bag gen_tf_e20_s4 gen_tf_e20_s5 gen_tf_e30_s6 gen_tf gen_tf_s1 gen_tf_s2 gen_tf_s3"
GOODPJW = "cat_te_d6 gamb_l3_r gamb_l4 gamb_l4_r glm_nb256 gtf_big_s21 gtf_big_s22 gtf_e20_s11 gtf_e20_s12 gtf_e20_s13 gtf_e20_s14 lgb_base lgb_pair_te_l4 lgb_te_l31 lgb_te_l3_cs8 lgb_te_l3_lr03 lgb_te_l3_r lgb_te_l3_s1 lgb_te_l3_sm100 lgb_te_l4 lgb_te_l4_r lgb_te_l8_r lgb_tok_te_l4 realmlp_base realmlp_tok realmlp_tok_s1 realmlp_tok_te_e8 realmlp_tok_te realmlp_tok_te_s1 realmlp_tokcat toktf_v1 toktf_v2 xgb_d4 xgb_te_d3 xgb_te_d3_s1"

def wrap(names, pad=8, width=112):
    lines, cur = [], ""
    for w in names.split():
        if len(cur) + len(w) + 1 > width - pad: lines.append(cur); cur = w
        else: cur = (cur + " " + w).strip()
    return ("\n" + " " * pad).join(lines + [cur])

DATASETS = {  # who: (owner/dataset, title, licence, what)
    "mamarin": ("georgymamarin/s6e12-oof-test-predictions-16-models-one-split", "S6E12 OOF + Test Predictions: 55 Models, One Split", "Apache 2.0", "16 models (the main table): boosting, RealMLP, field transformers"),
    "dimitrios": ("dimitriostsiakoulias/s6e12-attrition-oof-test-predictions", "S6E12 Attrition 23-Model OOF & Test Predictions", "CC0", "26 models: boosting, TabM, RealMLP, causal transformers"),
    "vedant": ("vedant26s/s6e12-gpt2-fixed-order-oof", "S6E12 GPT-2 Fixed Order: OOF + Test", "CC BY 4.0", "GPT-2 that reads each row as text, always in the same column order"),
    "next2060": ("next2060/s6e12-oof-judge", "S6E12 OOF + test: GenTF, GPT-2, GLMBoost, RealMLP", "Apache 2.0", "two GPT-2 readers and field transformers"),
    "next2060 ": ("next2060/s6e12-next2060-oof", "S6E12 OOF + test: GLM-boost, RealMLP, TabM", "CC0", "GLM-boost, TabM, RealMLP"),
    "samet": ("sametsssx/s6e12-oof-bank-glmboost-token-te", "S6E12 OOF Bank: Field-LLR GenTF + GLM-Boost", "CC0", "8 models: GAM, GLM-boost, boosting, RealMLP"),
    "giraffe": ("superduperspacezebra/s6e12-giraffe-pure-oof-bank", "S6E12 GIRAFFE-Pure 10F & 5F OOF Bank", "CC0", "16 networks, most of them read the row column by column"),
    "jinusun": ("jinusun/s6e12-generative-field-token-oof", "S6E12 generative field-token TF OOF", "CC0", "8 field transformers"),
    "goodpjw": ("goodpjw2008/s6e12-attrition-series-artifacts", "S6E12 attrition series artifacts", "CC0", "35 models: boosting, RealMLP, field transformers"),
}

def notebook(which):
    one = which == 1; count, strong, file = (62, 0.01, "09_clean62") if one else (122, 0.003, "10_wide122")
    who = ["mamarin", "dimitrios", "vedant", "next2060", "next2060 ", "samet"] + ([] if one else ["giraffe", "jinusun", "goodpjw"])
    cells = []
    title = "62 models, one logistic regression" if one else "122 models, one logistic regression"
    why = ("" if one else "\n**Why a second file:** for file 1, I chose the 62 models partly by hand. Here I choose no model by its score: every model of nine public datasets goes in if it was made on our 5 folds (section 4 lists the exceptions). A stronger penalty keeps the weights small. If one of my choices in file 1 was only luck, this file does not share it.\n")
    match = json.load(open(os.path.join(HERE, "match.json"))).get(file) if os.path.exists(os.path.join(HERE, "match.json")) else None
    match = f"\nThe file made here is practically the file I submitted: the rank correlation of the two is {match}. The small difference comes from training our three models again.\n" if match else ""
    cells.append(M(f"""# S6E12 · Final file {which} · {title}
Will an employee leave the company? The metric is ROC AUC. This notebook makes the file `{file}`.

| File | CV | Public |
|---|---:|---:|
| `{file}` | 0.83776 | {"0.83888" if one else "0.83887"} |
{match}{why}
**How it works**
1. Three models are trained here: a points model, stumps and trees.
2. {count - 3} models come from public prediction files (credits at the end). A file has two parts: a prediction for every train row, made by a model that never saw that row, and a prediction for every test row.
3. Every file is checked: same rows, same 5 folds.
4. One logistic regression gives every model a weight.

This notebook never uses the public score."""))
    cells.append(M("""## 1 · Data and folds
The folds are `StratifiedKFold(5, shuffle=True, random_state=42)`. Most public files use this split, so all predictions fit in one table."""))
    cells.append(C(f'''import os, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore", category=FutureWarning)
THREADS = min(8, os.cpu_count())
os.environ["OMP_NUM_THREADS"] = str(THREADS)
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder

T0 = time.time()
ROOT = next(p for p in (Path("/kaggle/input"), Path("data"), Path("../input")) if p.exists())

def folder(name):
    """The folder of a dataset, wherever Kaggle puts it"""
    return next(p for p in ROOT.glob(f"**/{{name}}") if p.is_dir())

DATA = folder("playground-series-s6e12")
train, test = pd.read_csv(DATA / "train.csv"), pd.read_csv(DATA / "test.csv")
y = (train["attrition"] == "Yes").to_numpy().astype(int)
n, m = len(train), len(test)
COLS = [c for c in test if c != "id"]
NUM = [c for c in COLS if train[c].dtype.kind in "if"]
TEXT = [c for c in COLS if c not in NUM]

def split(parts):
    """The fold number of every train row"""
    number = np.zeros(n, int)
    for k, (_, rows) in enumerate(StratifiedKFold(parts, shuffle=True, random_state=42).split(y, y)):
        number[rows] = k
    return number

def cv(score):
    """Mean AUC of the 5 folds"""
    return np.mean([roc_auc_score(y[fold == k], score[fold == k]) for k in range(5)])

fold = split(5)
print(f"train {{train.shape}}, test {{test.shape}} | share of Yes {{y.mean():.4f}} | {{len(NUM)}} number columns, {{len(TEXT)}} text columns")'''))
    cells.append(M("""## 2 · One scale for every model
Some files hold probabilities, others hold log-odds. `add` turns every model into one column of log-odds with mean 0 and spread 1 inside each fold. The test rows use the average mean and spread of the five folds."""))
    cells.append(C('''A, B = {}, {}          # model -> its train column, its test column

def add(name, oof, tst):
    oof, tst = np.asarray(oof, float).ravel(), np.asarray(tst, float).ravel()
    assert len(oof) == n and len(tst) == m and np.isfinite(oof).all() and np.isfinite(tst).all(), name
    if min(oof.min(), tst.min()) >= 0 and max(oof.max(), tst.max()) <= 1:       # probabilities -> log-odds
        oof, tst = np.clip(oof, 1e-6, 1 - 1e-6), np.clip(tst, 1e-6, 1 - 1e-6)
        oof, tst = np.log(oof / (1 - oof)), np.log(tst / (1 - tst))
    mean = np.array([oof[fold == k].mean() for k in range(5)])
    spread = np.array([oof[fold == k].std() for k in range(5)])
    A[name] = ((oof - mean[fold]) / spread[fold]).astype(np.float32)
    B[name] = ((tst - mean.mean()) / spread.mean()).astype(np.float32)'''))
    cells.append(M("""## 3 · Our three models
- **points:** every value of every column gets its own points, and a logistic regression adds them up.
- **stumps:** XGBoost with one column per tree, so columns are never combined.
- **trees:** XGBoost with depth 4, so columns can be combined.

Each model is trained five times, on 4 folds, and predicts the fold it did not see. The test rows get the average of the five."""))
    run = '''five_folds("points", points)
five_folds("stumps", boost(1940, max_depth=1, learning_rate=0.2, colsample_bytree=0.5))
five_folds("trees", boost(1600, max_depth=4, learning_rate=0.04, colsample_bytree=0.4))'''
    if QUICK: run = '''z = np.load("../../../oof/01_baselines.npz")        # quick test: our saved models
for k in ("points", "stumps", "trees"): add("ours:" + k, z["oof_" + k], z["test_" + k])'''
    free = "" if QUICK else "\ndel H, HT, X, XT, both          # free memory"
    cells.append(C(f'''def five_folds(name, fit):
    oof, tst = np.zeros(n), np.zeros(m)
    for k in range(5):
        a, b = np.where(fold != k)[0], np.where(fold == k)[0]
        oof[b], t = fit(a, b)
        tst += t / 5
    add("ours:" + name, oof, tst)
    print(f"{{name:<7}} AUC {{cv(oof):.5f}} | {{time.time() - T0:.0f}} s", flush=True)

# points: one column per value, income cut into 60 groups
cuts = np.quantile(train["monthly_income"], np.linspace(0, 1, 61)[1:-1])
def values(frame):
    out = frame[COLS].copy()
    out["monthly_income"] = np.searchsorted(cuts, out["monthly_income"])
    return out.astype(str)
one = OneHotEncoder(min_frequency=100, handle_unknown="infrequent_if_exist", dtype=np.float32).fit(values(train))
H, HT = one.transform(values(train)).tocsr(), one.transform(values(test)).tocsr()

def points(a, b):
    model = LogisticRegression(C=0.05, max_iter=300).fit(H[a], y[a])
    return model.decision_function(H[b]), model.decision_function(HT)

# stumps and trees: text columns as codes
both = pd.concat([train[COLS], test[COLS]], ignore_index=True)
for c in TEXT:
    both[c] = both[c].astype(str).astype("category").cat.codes
X, XT = both.iloc[:n], both.iloc[n:]

def boost(rounds, **more):
    par = dict(objective="binary:logistic", tree_method="hist", nthread=THREADS, max_bin=512, subsample=0.8,
               min_child_weight=50, reg_lambda=5, seed=0, **more)
    def fit(a, b):
        model = xgb.train(par, xgb.QuantileDMatrix(X.iloc[a], y[a], max_bin=512), rounds)
        return [model.predict(xgb.DMatrix(part), output_margin=True) for part in (X.iloc[b], XT)]
    return fit

{run}{free}'''))
    gen = "gpt2 gentf_random" + ("" if one else " gentf_fixed_bag4")
    extra = ("""

- `MADE_ON_10` holds two files that I left out. They show what a failed check looks like in section 5.
- The strongest single public model, `gentf_fixed_bag4` of next2060 (0.83735 alone), is not in this list. I tested it on top of the 62: it adds nothing, because the other transformers already know the same.""" if one else """

Left out from the start:
- the 39 extra models of mamarin's dataset: experiments, for example on stopping rules and removed inputs
- four `giraffe_k60` files: each one is almost exactly the average of two other `giraffe` files
- the `giraffe` files called v4, v5, v6 and blend: mixes of the author's own models
- `realmlp` and `glmboost` of next2060: the same train predictions as two files that are already here""")
    cells.append(M("""## 4 · Public prediction files
`TABLES` are datasets with one column per model. `ARRAYS` are datasets with one file per model. When a file has row ids or fold numbers, they must be the same as ours.""" + extra))
    arrays = f'''    ("samet", "{DATASETS['samet'][0].split('/')[1]}", """
        {wrap(SAMET if one else SAMET + " " + SAMET10)}"""),
'''
    if not one:
        arrays += f'''    ("giraffe", "{DATASETS['giraffe'][0].split('/')[1]}", """
        {wrap(GIRAFFE + " " + GIRAFFE10)}"""),
    ("jinusun", "{DATASETS['jinusun'][0].split('/')[1]}", """
        {wrap(JINUSUN)}"""),
    ("goodpjw", "{DATASETS['goodpjw'][0].split('/')[1]}", """
        {wrap(GOODPJW)}"""),
'''
    ten = f'''
MADE_ON_10 = ("samet", "{DATASETS['samet'][0].split('/')[1]}", "fieldllr_lr fo10_mean")''' if one else ""
    loop = "ARRAYS + [MADE_ON_10]" if one else "ARRAYS"
    cells.append(C(f'''def same(names):
    return {{k: [k] for k in names.split()}}

TABLES = [      # who, dataset, train file, test file, model: its columns (several columns = several seeds, averaged)
    ("mamarin", "{DATASETS['mamarin'][0].split('/')[1]}", "oof.parquet", "test.parquet", same("""
        {wrap(MAMARIN)}""")),
    ("dimitrios", "{DATASETS['dimitrios'][0].split('/')[1]}", "oof_predictions.parquet", "test_predictions.parquet", same("""
        {wrap(DIMITRIOS)}""")),
    ("vedant", "{DATASETS['vedant'][0].split('/')[1]}", "gpt2_oof.parquet", "gpt2_test.parquet", {{"gpt2": ["gpt2_llr"]}}),
    ("next2060", "s6e12-oof-judge", "base_oof.csv", "base_test.csv", same("{gen}")),
    ("next2060", "s6e12-oof-judge", "gpt2_own_oof.csv", "gpt2_own_test.csv", {{"gpt2_own": ["gpt2_llr"]}}),
    ("next2060", "s6e12-next2060-oof", "oof.csv", "test.csv", same("glmboost_pair tabm glmboost_pair_xgb")
        | {{"realmlp_5_seeds": [f"realmlp_dec1_s{{s}}" for s in range(42, 47)]}}),
    ("yekenot", "s6e12-oof-judge", "yekenot_realmlp_oof.csv", "yekenot_realmlp_test.csv", {{"realmlp": ["attrition"]}}),
]
ARRAYS = [      # who, dataset, models (files <model>_oof.npy and <model>_test.npy)
{arrays}]{ten}

def read(path):
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)

for who, data, f_train, f_test, names in TABLES:
    a, b = read(folder(data) / f_train), read(folder(data) / f_test)
    for part, ours in ((a, train), (b, test)):
        assert "id" not in part or (part["id"].to_numpy() == ours["id"].to_numpy()).all(), data
    assert "fold" not in a or (a["fold"].to_numpy() == fold).all(), data
    for k, cols in names.items():
        add(f"{{who}}:{{k}}", a[cols].mean(axis=1), b[cols].mean(axis=1))
for who, data, names in {loop}:
    for k in names.split():
        add(f"{{who}}:{{k}}", np.load(folder(data) / f"{{k}}_oof.npy"), np.load(folder(data) / f"{{k}}_test.npy"))

names = list(A)
A, B = np.column_stack([A[k] for k in names]), np.column_stack([B[k] for k in names])
source = np.array([k.split(":")[0] for k in names])
print(f"{{len(names)}} models | {{time.time() - T0:.0f}} s")
print("the sources:", ", ".join(f"{{s}} {{(source == s).sum()}}" for s in dict.fromkeys(source)))'''))
    cells.append(M("""## 5 · Two checks
**Right rows.** On the train rows, the AUC must be normal. On the test rows, the column must agree with our own trees. A file with its rows in the wrong order would have a correlation near 0.

**5 folds, not 10.** Some public files were made on 10 folds. Their models have already seen half of the labels in the fold that we score, so they look better in our CV than they are. With the same seed, the 10-fold split cuts each of our folds in two halves, and a 10-fold file has a different model in each half. Its predictions then jump between the halves. `jump` measures this, after removing what our own three models explain:
- a normal file gives about 10, and only 1 in 1,000 normal files goes above 30
- a file above 30 is left out""" + ("" if one else "\n\nSo this check chooses the models, not me.")))
    cells.append(C(f'''own = [names.index("ours:" + k) for k in ("points", "stumps", "trees")]
trees = own[2]
half = split(10) % 2 == 0
jump = np.zeros(len(names))
for k in range(5):
    r = np.where(fold == k)[0]
    V, P, h = A[r].astype(float), A[r][:, own].astype(float), half[r]
    P = np.column_stack([np.ones(len(r)), P, P ** 2, P[:, 2] ** 3])
    rest = V - P @ np.linalg.lstsq(P, V, rcond=None)[0]                 # what our own models do not explain
    for u in (rest, rest * A[r][:, [trees]]):                           # a jump of the average, and of the slope
        jump += (u[h].mean(0) - u[~h].mean(0)) ** 2 / (u[h].var(0) / h.sum() + u[~h].var(0) / (~h).sum())
jump[own] = 0                                                           # we know how these were made
keep = jump < 30

score = np.array([cv(A[:, j]) for j in range(len(names))])
agree = np.array([np.corrcoef(B[:, j], B[:, trees])[0, 1] for j in range(len(names))])
assert score.min() > 0.82 and agree.min() > 0.9
print("source      models   AUC on train         agreement on test   highest jump")
for s in dict.fromkeys(source):
    q = keep & (source == s)
    print(f"{{s:<12}}{{q.sum():>4}}     {{score[q].min():.5f}} - {{score[q].max():.5f}}    {{agree[q].min():.3f}} or more     {{jump[q].max():7.1f}}")
print("\\nleft out, made on 10 folds:")
for j in np.where(~keep)[0]:
    print(f"   {{names[j]:<38}} AUC {{score[j]:.5f}} | jump {{jump[j]:.0f}}")
names, source, A, B = [k for k, q in zip(names, keep) if q], source[keep], A[:, keep], B[:, keep]
assert len(names) == {count}
print(f"\\n{{len(names)}} models stay | {{time.time() - T0:.0f}} s")'''))
    cells.append(M("""## 6 · Test columns that fit the train columns
A train prediction comes from one model. A test prediction is often the average of five models, or comes from one model trained on all rows. So the test column can be a little flatter or steeper than the train column, and the weights would not fit it exactly.

I describe every column with simple functions of the raw inputs, once on the train rows and once on the test rows. Then I shift the test column by the difference. The change is very small."""))
    cells.append(C('''both = pd.concat([train[COLS], test[COLS]], ignore_index=True)
Z = both[NUM].to_numpy(float)
Z = (Z - Z[:n].mean(0)) / Z[:n].std(0)
F = np.hstack([Z, Z ** 2 - 1, pd.get_dummies(both[TEXT].astype(str), drop_first=True).to_numpy(float)])
s = LogisticRegression(C=1.0, max_iter=300).fit(F[:n], y).decision_function(F)      # a plain score of the inputs
s = (s - s[:n].mean()) / s[:n].std()
bends = np.quantile(s[:n], np.linspace(0.02, 0.98, 9))[1:-1]
F = np.hstack([np.ones((n + m, 1)), s[:, None], np.maximum(s[:, None] - bends, 0), F]).astype(np.float32)

def link(F, V):
    """Weights of the simple functions that describe the columns V best (in blocks of rows, to save memory)"""
    FF, FV = 0, 0
    for i in range(0, len(F), 50_000):
        f = F[i:i + 50_000].astype(float)
        FF, FV = FF + f.T @ f, FV + f.T @ V[i:i + 50_000]
    return np.linalg.solve(FF / len(F) + 1e-6 * np.eye(F.shape[1]), FV / len(F))

shift = F[n:] @ (link(F[n:], B) - link(F[:n], A)).astype(np.float32)
B = (B - shift).astype(np.float32)
size = shift.std(0)
print(f"{F.shape[1]} functions of the inputs | typical shift {np.median(size):.3f}, largest {size.max():.3f} ({names[size.argmax()]}), where 1 is the spread of a column")'''))
    grid = "(0.001, 0.003, 0.01, 0.03, 0.1)"
    cells.append(M(f"""## 7 · The stack
One logistic regression on the {count} columns. The weights come from 4 folds, and the score from the fold they did not see. A small `C` means a strong penalty, so small weights. This file uses C = {strong:g}.

The second table adds the sources one after the other. The order matters: a later source looks weaker, because the earlier ones already know most of it."""))
    cells.append(C(f'''def fit(rows, used, C):
    """The first `used` columns, on these rows"""
    return LogisticRegression(C=C, solver="newton-cholesky", max_iter=50).fit(A[rows, :used], y[rows])

def stack(used, C):
    out = np.zeros(n)
    for k in range(5):
        out[fold == k] = A[fold == k, :used] @ fit(fold != k, used, C).coef_[0]
    return out

for C in {grid}:
    print(f"C = {{C:<6}} CV {{cv(stack(len(names), C)):.6f}}", flush=True)

C, used, before = {strong:g}, 0, None
print(f"\\nbest single model: {{names[score[keep].argmax()]}} {{score[keep].max():.5f}}\\nsources added one by one, C = {{C}}:")
for s in dict.fromkeys(source):
    used += (source == s).sum()
    now = cv(stack(used, C))
    print(f"   + {{s:<10}} {{used:>4}} models | CV {{now:.6f}}" + ("" if before is None else f" | gain {{now - before:+.6f}}"), flush=True)
    before = now
print(f"{{time.time() - T0:.0f}} s")'''))
    cells.append(M("""## 8 · Final fit and submission
The last fit uses all train rows. Negative weights are normal here: the models are very similar, and the regression works with their differences."""))
    cells.append(C('''final = fit(np.arange(n), len(names), C)
w = final.coef_[0]
print("largest weights:")
for j in np.argsort(-np.abs(w))[:10]:
    print(f"   {names[j]:<38} {w[j]:+.3f}")

out = pd.DataFrame({"id": test["id"], "attrition": final.predict_proba(B)[:, 1].astype(float)})
sample = pd.read_csv(DATA / "sample_submission.csv")
assert (out["id"] == sample["id"]).all() and out["attrition"].between(0, 1).all()
out.to_csv("submission.csv", index=False)
print(f"\\nsubmission.csv: {len(out)} rows, mean prediction {out['attrition'].mean():.4f} | {time.time() - T0:.0f} s")
print(out.head().to_string(index=False))'''))
    lines = "\n".join(f"| {k.strip()} | [{t}](https://www.kaggle.com/datasets/{p}) | {l} | {w} |" for k, (p, t, l, w) in DATASETS.items() if k in who)
    cells.append(M(f"""## Credits
Most of the score comes from these public files. Thank you to their authors!

| Name here | Dataset | Licence | What it holds |
|---|---|---|---|
{lines}
| yekenot | [PS·S6·E12: RealMLP · PyTabKit](https://www.kaggle.com/code/yekenot/ps-s6-e12-realmlp-pytabkit), copied in the first next2060 dataset | Apache 2.0 | RealMLP |

The counts are the models used in this notebook."""))
    nb = nf.v4.new_notebook(cells=cells); nb.metadata.kernelspec = dict(name="python3", display_name="Python 3", language="python"); nb.metadata.language_info = dict(name="python")
    for i, c in enumerate(nb.cells): c["id"] = f"cell-{i:02d}"
    slug, name = ("s6e12-final-1-clean-62", "S6E12 final 1 clean 62") if one else ("s6e12-final-2-wide-122", "S6E12 final 2 wide 122")
    d = os.path.join(HERE, "quick" if QUICK else "", slug); os.makedirs(d, exist_ok=True); path = os.path.join(d, slug + ".ipynb")
    if "text" in sys.argv[1:]:
        done = nf.read(path, 4); assert [c.source for c in done.cells if c.cell_type == "code"] == [c.source for c in nb.cells if c.cell_type == "code"], "the code has changed: run the notebook again"
        for old, new in zip(done.cells, nb.cells):
            if old.cell_type == "markdown": old.source = new.source
        nb = done
    nf.write(nb, path)
    json.dump({"id": "assersaadaoui/" + slug, "title": name, "code_file": slug + ".ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": False,
               "dataset_sources": [DATASETS[k][0] for k in who], "competition_sources": ["playground-series-s6e12"], "kernel_sources": [], "model_sources": []}, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    print(slug, len(cells), "cells")

for w in (1, 2): notebook(w)
