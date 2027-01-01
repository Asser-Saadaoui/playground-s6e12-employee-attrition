"""Notebook of files 15 and 16. The first six sections are the ones of the finished notebook 2 (122 models); the rest is new.
python build_nb.py          writes the notebook without outputs
python build_nb.py text     changes only the text cells of the finished notebook, keeps the outputs"""
import os, sys
import nbformat as nf
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); OUT = os.path.join(R, "../notebooks/05_family_penalties_and_blend.ipynb")
M, C = nf.v4.new_markdown_cell, nf.v4.new_code_cell
old = nf.read(os.path.join(R, "../notebooks/02_final_122_models.ipynb"), 4).cells
code = lambda i: C(old[i].source); text = lambda i: M(old[i].source)
clean = open(os.path.join(R, "final/build.py")).read()
grab = lambda name: clean.split(f'\n{name} = "', 1)[1].split('"', 1)[0]
FILE1 = {"mamarin": grab("MAMARIN"), "dimitrios": grab("DIMITRIOS"), "samet": grab("SAMET")}

cells = [M("""# S6E12 · Files 15 and 16 · one penalty per family of models
Will an employee leave the company? The metric is ROC AUC.

| File | What it is | CV | Public |
|---|---|---:|---:|
| `13_clean62_readers` | the best file before: 65 columns, one penalty for all | 0.837826 | 0.83897 |
| `15_family_penalties` | 65 and 125 columns, one penalty per family, mean of the two | 0.837841 | 0.83899 |
| `16_blend_three_public_stacks` | 60 % file 15 + 40 % three public stacks | not possible | 0.83898 |

The files made here are practically the submitted ones: rank correlation 0.9999999 for both. The small difference comes from training our three models again.

Sections 1 to 6 are the same as in the notebook of the 122 models. The public score is never used to choose anything."""),
    text(1), code(2), text(3), code(4), text(5), code(6), text(7), code(8), text(9), code(10), text(11), code(12)]

cells += [M("""## 7 · Our own readers
Three columns from two earlier runs: a DistilGPT-2 reader, the mean of 19 GPT-2 readers, the mean of 28 small networks. Every reader has its own fixed column order."""),
C('''def column(oof, tst):
    add("new", oof, tst)
    return A_new.pop("new"), B_new.pop("new")

A_new, B_new = {}, {}
table, table_test = A, B            # the 122 columns
A, B = A_new, B_new                 # `add` writes here

z = np.load(folder("s6e12-distilgpt2-two-readings") / "distil_gpt2.npz")
distil = column(z["oof"], np.mean([z[f"test_{k}"] for k in range(5)], axis=0))

z = np.load(folder("s6e12-many-readers") / "gpt2_orders.npz")
done = z["done"].all(axis=1)        # readers with all five folds
gpt_oof, gpt_test = z["oof"][done], z["test"][done]
gpt2 = column(gpt_oof.mean(0), gpt_test.mean(0))

z = np.load(folder("s6e12-many-readers") / "small_networks.npz")
small = column(z["oof"].mean(0), z["test"].mean(0))

A = np.column_stack([table, distil[0], gpt2[0], small[0]])
B = np.column_stack([table_test, distil[1], gpt2[1], small[1]])
names += ["ours:distilgpt2_reader", "ours:gpt2_19_readers", "ours:small_28_networks"]
del table, table_test, z

one = [cv(v) for v in gpt_oof]
print(f"one GPT-2 reader        {min(one):.5f} - {max(one):.5f}")
print(f"mean of {len(one)} GPT-2 readers {cv(A[:, -2]):.5f}")
print(f"DistilGPT-2 reader      {cv(A[:, -3]):.5f}")
print(f"mean of 28 small ones   {cv(A[:, -1]):.5f}")
print(f"\\n{A.shape[1]} columns | {time.time() - T0:.0f} s")'''),
M("""## 8 · Families
The stack had one penalty for all columns. But 40 boosting models are nearly copies of each other, and a GPT-2 reader is not. So every family gets its own penalty.

- **small table:** the 62 models of file 1 + our three columns = 65
- **wide table:** all 122 + the same three = 125

The family comes from the name of the model. `giraffe_halnet_v2` is a network, but no rule catches its name, so it sits with the trees, as in the submitted file."""),
C(f'''FILE_1 = {{f"mamarin:{{k}}" for k in """{FILE1["mamarin"]}""".split()}}
FILE_1 |= {{f"dimitrios:{{k}}" for k in """{FILE1["dimitrios"]}""".split()}}
FILE_1 |= {{f"samet:{{k}}" for k in """{FILE1["samet"]}""".split()}}

def in_file_1(k):
    return k in FILE_1 or k.split(":")[0] in ("ours", "vedant", "yekenot") or (k.startswith("next2060:") and "fixed_bag4" not in k)

def family(k):
    k = k.lower()
    if "gpt2" in k:
        return "gpt2"
    if any(v in k for v in ("gen_tf", "gtf", "toktf", "causal", "gru", "lstm", "hybrid", "gentf", "small_28", "fast_d192", "hybgen", "recgen", "fieldllr")):
        return "gen"                # networks that write the row column by column
    if any(v in k for v in ("mlp", "tabm")):
        return "mlp"
    if any(v in k for v in ("glm_", "points", "stumps", "gam", "ebm")) and "xgb" not in k and "lgb" not in k:
        return "linear"
    return "tree"

FAMILIES = ["gpt2", "gen", "mlp", "tree", "linear"]
fam = np.array([family(k) for k in names])
SMALL = np.array([j for j, k in enumerate(names) if in_file_1(k)])
WIDE = np.arange(len(names))
assert len(SMALL) == 65 and len(WIDE) == 125

score = np.array([cv(A[:, j]) for j in range(len(names))])
print("family    small   wide   best alone")
for f in FAMILIES:
    print(f"{{f:<8}}{{(fam[SMALL] == f).sum():>6}}{{(fam == f).sum():>7}}     {{score[fam == f].max():.5f}}   {{names[np.where(fam == f)[0][score[fam == f].argmax()]]}}")'''),
M("""## 9 · Choose the penalties without looking at the scored fold
For each fold: the other four folds choose the penalties and the weights, then the fold is scored. The choice uses the log-loss, not the AUC.

To try hundreds of penalties, the log-loss is replaced by its quadratic form around one fit. Then a stack is one small linear system. Two more splits (seeds 7 and 17) check that the gain does not belong to one split."""),
C('''def split_of(seed):
    number = np.zeros(n, int)
    for k, (_, rows) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(y, y)):
        number[rows] = k
    return number

SPLITS = [fold, split_of(7), split_of(17)]
cell = SPLITS[0] * 25 + SPLITS[1] * 5 + SPLITS[2]                  # 125 groups of rows: every split can be built from them
part = [np.arange(125) // 25, np.arange(125) // 5 % 5, np.arange(125) % 5]

def quadratic(X):
    """log-loss around one fit, as sums per group: loss(w) = w H w / 2 - c w"""
    base = LogisticRegression(C=0.02, solver="newton-cholesky", max_iter=50).fit(X, y)
    z = X @ base.coef_[0]
    q = 1 / (1 + np.exp(-(z + base.intercept_[0])))
    s = q * (1 - q)
    u = z + (y - q) / s
    H, c = np.zeros((125, X.shape[1], X.shape[1])), np.zeros((125, X.shape[1]))
    for j in range(125):
        r = np.where(cell == j)[0]
        v = X[r].astype(float)
        v -= s[r] @ v / s[r].sum()
        H[j], c[j] = (v * s[r][:, None]).T @ v, v.T @ (s[r] * u[r])
    return H, c

class Stack:
    def __init__(self, used, flat):
        self.X, self.used, self.flat = A[:, used], used, flat       # flat: the one penalty used before
        self.H, self.c = quadratic(self.X)
        self.f = np.array([FAMILIES.index(v) for v in fam[used]])
        self.weak = np.minimum((score[used].max() - score[used]) * 1000, 5)

    def penalty(self, t):
        """t: log penalty of the five families, then the extra for every 0.001 AUC below the best model"""
        return np.exp(t[self.f] + t[5] * self.weak)

    def weights(self, groups, pen):
        return np.linalg.solve(self.H[groups].sum(0) + np.diag(pen), self.c[groups].sum(0))

    def choose(self, groups, folds):
        """coordinate search, log-loss on left-out folds inside `groups`"""
        def loss(t):
            total = 0
            for out in folds:
                w = self.weights(groups & ~out, self.penalty(t))
                total += w @ self.H[out].sum(0) @ w / 2 - self.c[out].sum(0) @ w
            return total
        t = np.r_[np.full(5, np.log(100.0)), 0]
        best, step = loss(t), np.r_[np.full(5, 1.6), 0.4]
        for _ in range(3):
            for j in range(6):
                for sign in (1, -1):
                    while True:
                        new = t.copy(); new[j] += sign * step[j]
                        value = loss(new)
                        if value < best - 1e-3 and abs(new[j]) < 12:
                            t, best = new, value
                        else:
                            break
            step = step / 2
        return t

small_stack, wide_stack = Stack(SMALL, 1 / 0.01), Stack(WIDE, 1 / 0.003)
print(f"ready | {time.time() - T0:.0f} s")'''),
C('''rows = {k: np.zeros((3, 5)) for k in ("small, one penalty (file 13)", "small, per family", "wide, one penalty (file 14)", "wide, per family", "mean of the two (file 15)")}
chosen = {}
for i, number in enumerate(SPLITS):
    for k in range(5):
        r, groups, both_new = number == k, part[i] != k, 0
        folds = [groups & (part[i] == j) for j in range(5) if j != k]
        for name, st in (("small", small_stack), ("wide", wide_stack)):
            before = "file 13" if name == "small" else "file 14"
            rows[f"{name}, one penalty ({before})"][i, k] = roc_auc_score(y[r], st.X[r] @ st.weights(groups, np.full(len(st.used), st.flat)))
            t = st.choose(groups, folds)
            if i == 0:
                chosen[name, k] = t
            v = st.X[r] @ st.weights(groups, st.penalty(t))
            rows[f"{name}, per family"][i, k] = roc_auc_score(y[r], v)
            both_new = both_new + v
        rows["mean of the two (file 15)"][i, k] = roc_auc_score(y[r], both_new)

first = rows["small, one penalty (file 13)"]
print("gain over file 13 in 0.00001 AUC, and folds that got better\\n")
print(f"{'':<32}{'CV':>9}   our split      seed 7       seed 17")
for k, v in rows.items():
    gain = (v - first) * 1e5
    print(f"{k:<32}{v[0].mean():.6f}" + "".join(f"  {g.mean():+5.2f} {(g > 0).sum()}/5 " for g in gain))
print(f"\\n{time.time() - T0:.0f} s")'''),
M("""## 10 · Final fit: file 15
The penalties are chosen once more, now with all five folds. The last fit is an exact logistic regression on all train rows."""),
C('''def exact(X, pen, r):
    """Logistic regression with its own penalty for every column: the same as dividing the column by the root of its penalty"""
    size = 1 / np.sqrt(pen)
    model = LogisticRegression(C=1.0, solver="newton-cholesky", max_iter=50, tol=1e-8).fit((X[r] * size).astype(float), y[r])
    return model.coef_[0] * size, model.intercept_[0]

everything, five = np.ones(125, bool), [part[0] == k for k in range(5)]
oof, tst = np.zeros(n), np.zeros(m)
print("total weight per family")
for name, st in (("small", small_stack), ("wide", wide_stack)):
    for k in range(5):                                  # exact CV with the penalties of each fold
        w, b = exact(st.X, st.penalty(chosen[name, k]), fold != k)
        oof[fold == k] += (st.X[fold == k] @ w + b) / 2
    w, b = exact(st.X, st.penalty(st.choose(everything, five)), np.arange(n))
    tst += (B[:, st.used] @ w + b) / 2
    print(f"  {name:<6}" + "".join(f"  {f} {w[fam[st.used] == f].sum():+.2f}" for f in FAMILIES), flush=True)
print(f"\\nfile 15, exact CV {cv(oof):.6f}")

sample = pd.read_csv(DATA / "sample_submission.csv")
def write(log_odds, name):
    out = pd.DataFrame({"id": test["id"], "attrition": 1 / (1 + np.exp(-log_odds))})
    assert (out["id"] == sample["id"]).all() and out["attrition"].between(0, 1).all()
    out.to_csv(name, index=False)
    print(f"{name}: {len(out)} rows, mean {out['attrition'].mean():.4f} | {time.time() - T0:.0f} s")

write(tst, "submission_15_family_penalties.csv")'''),
M("""## 11 · File 16: three public stacks
Two files that are equally good but make different mistakes are better together. No label is needed to see how different they are:

gain of a 50:50 mean = mean of p · (1 − p) · d² / 8, with d = difference of the log-odds on a test row

The three stacks were chosen by their authors with CV, not with the public score. Some of their members use 10 folds, so their CV is too kind and cannot decide the share. I took 40 % for the three together, before seeing a public score of the blend."""),
C('''OTHERS = {
    "dhananjayk2609": ("s6e12-who-leaves-staircase-honest-stack", "stack_test.csv"),
    "firefox0331": ("s6e12-nested-cv-stack-picked-by-cv", "submission.csv"),
    "next2060": ("s6e12-adding-public-oofs-which-gains-are-real", "submission.csv"),
}
def same_values(v):
    """the order of v with the values of file 15"""
    out = np.empty(m)
    out[np.argsort(np.asarray(v), kind="stable")] = np.sort(tst)
    return out

other = {k: same_values(pd.read_csv(folder(a) / b).set_index("id").loc[test["id"]].iloc[:, 0]) for k, (a, b) in OTHERS.items()}
p = 1 / (1 + np.exp(-tst))
stacks = {"file 15": tst} | other
print("gain of a 50:50 mean if both are equally good, in 0.00001 AUC\\n")
print(f"{'':<16}" + "".join(f"{k:>16}" for k in stacks))
for a, u in stacks.items():
    print(f"{a:<16}" + "".join(f"{(p * (1 - p) * (u - v) ** 2).mean() / 8 * 1e5:>16.1f}" for v in stacks.values()))
print()
write(0.6 * tst + 0.4 * np.mean(list(other.values()), axis=0), "submission_16_blend.csv")'''),
M(old[17].source.replace("The counts are the models used in this notebook.", """**Stacks in file 16:** [dhananjayk2609](https://www.kaggle.com/code/dhananjayk2609/s6e12-who-leaves-staircase-honest-stack), [firefox0331](https://www.kaggle.com/code/firefox0331/s6e12-nested-cv-stack-picked-by-cv), [next2060](https://www.kaggle.com/code/next2060/s6e12-adding-public-oofs-which-gains-are-real)."""))]

nb = nf.v4.new_notebook(cells=cells); nb.metadata.kernelspec = dict(name="python3", display_name="Python 3", language="python"); nb.metadata.language_info = dict(name="python")
for i, c in enumerate(nb.cells): c["id"] = f"cell-{i:02d}"
if "text" in sys.argv[1:]:
    done = nf.read(OUT, 4); assert [c.source for c in done.cells if c.cell_type == "code"] == [c.source for c in nb.cells if c.cell_type == "code"], "the code has changed: run the notebook again"
    for a, b in zip(done.cells, nb.cells):
        if a.cell_type == "markdown": a.source = b.source
    nb = done
else: assert not os.path.exists(OUT) or "again" in sys.argv[1:], "the notebook exists already"
for i, c in enumerate(nb.cells):
    if c.cell_type == "code": compile(c.source, f"cell {i}", "exec")
nf.write(nb, OUT); print(OUT, len(nb.cells), "cells")
