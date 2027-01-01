"""Notebook of files 17 and 18. Sections 1 to 6 are the ones of notebook 05.
python build_nb06.py          writes the notebook without outputs
python build_nb06.py text     changes only the text cells of the finished notebook, keeps the outputs"""
import os, sys
import nbformat as nf
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "../../notebooks/06_two_networks_and_public_stacks.ipynb")
M, C = nf.v4.new_markdown_cell, nf.v4.new_code_cell
g = {"__file__": os.path.join(HERE, "build_nb.py"), "__name__": "part"}; exec(open(os.path.join(HERE, "build_nb.py")).read().split("\nnb = nf.v4.new_notebook")[0], g); old = g["cells"]
def change(cell, *pairs):
    s = cell.source
    for a, b in pairs: assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
    return (C if cell.cell_type == "code" else M)(s)

cells = [M("""# S6E12 · Files 17 and 18 · two new networks and two public stacks
Will an employee leave the company? The metric is ROC AUC.

| File | What it is | CV | Public |
|---|---|---:|---:|
| `15_family_penalties` | the best file before | 0.837841 | 0.83899 |
| `17_two_gam_networks` | file 15 + two public networks | 0.837888 | 0.83903 |
| `18_mix_with_public_solus` | 30 % file 17 + 70 % two public stacks | 0.838004 | 0.83920 |

70 % of file 18 is the work of [anshumansingh001](https://www.kaggle.com/anshumansingh001), from a public CC0 dataset. File 17 is our own stack.
@@SAME@@
Sections 1 to 6 are the same as in notebook 05. The public score is never used to choose anything.""")]
cells += [*old[1:10], change(old[10], ("names, source, A, B = [k for k, q", "left_out = {names[j]: A[:, j].copy() for j in np.where(~keep)[0]}       # needed again in section 9\nnames, source, A, B = [k for k, q")), *old[11:13]]

cells += [M("""## 7 · Our readers and two new networks
Three columns from two earlier runs: a DistilGPT-2 reader, the mean of 19 GPT-2 readers, the mean of 28 small networks. Every reader has its own fixed column order.

The two new columns are public files by anshumansingh001. A GAM makes a first prediction from 379 inputs, then a network learns only what the GAM misses. One network is a TabM, the other a small residual network, 3 seeds each."""),
change(old[14], ("A = np.column_stack([table, distil[0], gpt2[0], small[0]])\nB = np.column_stack([table_test, distil[1], gpt2[1], small[1]])\nnames += [\"ours:distilgpt2_reader\", \"ours:gpt2_19_readers\", \"ours:small_28_networks\"]",
"""NETS = folder("s6e12-endgame-r383-r385") / "r383"
tabm, resmlp = [column(np.load(NETS / f"383_clean_gam_offset_{k}_3s_oof.npy"), np.load(NETS / f"383_clean_gam_offset_{k}_3s_test.npy"))
                for k in ("tabm_k16", "plr_swiglu_resmlp")]

new = [distil, gpt2, small, tabm, resmlp]
A = np.column_stack([table] + [v[0] for v in new])
B = np.column_stack([table_test] + [v[1] for v in new])
names += ["ours:distilgpt2_reader", "ours:gpt2_19_readers", "ours:small_28_networks", "anshuman:gam_tabm", "anshuman:gam_resmlp"]"""),
("cv(A[:, -2])", "cv(gpt2[0])"), ("cv(A[:, -3])", "cv(distil[0])"), ("""print(f"mean of 28 small ones   {cv(A[:, -1]):.5f}")""", """print(f"mean of 28 small ones   {cv(small[0]):.5f}")
print(f"new: TabM on a GAM      {cv(tabm[0]):.5f}")
print(f"new: ResMLP on a GAM    {cv(resmlp[0]):.5f}")""")),
M("""## 8 · Families
Every family of models gets its own penalty, as in file 15. The two new networks are a family of their own.

- **small table:** the 62 models of file 1 + our three readers + the two networks = 67
- **wide table:** all 122 + the same five = 127"""),
change(old[16], ('"ours", "vedant", "yekenot")', '"ours", "vedant", "yekenot", "anshuman")'), ("    k = k.lower()\n", "    k = k.lower()\n    if k.startswith(\"anshuman\"):\n        return \"gam_net\"\n"), ('FAMILIES = ["gpt2", "gen", "mlp", "tree", "linear"]', 'FAMILIES = ["gpt2", "gen", "mlp", "tree", "linear", "gam_net"]'),
("WIDE = np.arange(len(names))\nassert len(SMALL) == 65 and len(WIDE) == 125", "WIDE = np.arange(len(names))\nis_new = fam == \"gam_net\"\nSMALL_15, WIDE_15 = SMALL[~is_new[SMALL]], WIDE[~is_new]          # the columns of file 15\nassert len(SMALL) == 67 and len(WIDE) == 127 and len(SMALL_15) == 65")),
M("""## 9 · Have the new files seen the answers?
A file made on 10 folds has seen half of the answers in the fold that we score, so it looks better than it is. The jump of section 5 finds such files. Here is a second check that looks for the answers themselves.

Each fold has two halves. From the answers of one half I learn a small correction of our stack, one weight per value. Every row gets two corrections: one from other rows of its own half, one from the other half. An honest file has no reason to agree more with one of them. A 10-fold file has seen the answers of the other half.

`preference`: how much more a file agrees with the other half, in standard errors.

The two public stacks by the same author, used in section 12, are checked too."""),
C('''def same_values(v, like):
    """the order of v with the values of `like`"""
    out = np.empty(len(like))
    out[np.argsort(v, kind="stable")] = np.sort(like)
    return out

def by_fold(v, like):
    out = np.empty(n)
    for k in range(5):
        out[fold == k] = same_values(v[fold == k], like[fold == k])
    return out

PUBLIC = folder("s6e12-endgame-final-375v2-and-380")
STACKS = {k: PUBLIC / f"375v2_{k}" / f"375v2_Track_{k}_Arm1_Anchor_Plus_361v3_BlendMT" for k in ("16u", "22u")}
public_oof = {k: np.load(f"{f}_oof.npy").ravel() for k, f in STACKS.items()}
public_test = {k: np.load(f"{f}_test.npy").ravel() for k, f in STACKS.items()}

# our stack before the new files: 65 columns, one penalty, honest predictions
before = np.zeros(n)
for k in range(5):
    a = fold != k
    model = LogisticRegression(C=0.01, solver="newton-cholesky", max_iter=50).fit(A[a][:, SMALL_15], y[a])
    before[~a] = model.decision_function(A[~a][:, SMALL_15])
p = 1 / (1 + np.exp(-before))
q = p * (1 - p)

# one column per value, number columns with many values in 20 groups
Z = []
for c in COLS:
    v = train[c] if train[c].nunique() <= 60 else pd.qcut(train[c], 20, labels=False, duplicates="drop")
    v = pd.get_dummies(v.astype(str), dtype=np.float32).to_numpy()
    Z.append(v[:, v.sum(0) > 1500])
Z = np.hstack(Z)

half = split(10) % 2
chunk = np.random.default_rng(1).integers(0, 5, n)
own_half, other_half = np.zeros(n), np.zeros(n)
for k in range(5):
    rows_of = {(h, c): np.where((fold == k) & (half == h) & (chunk == c))[0] for h in (0, 1) for c in range(5)}
    sums = {i: ((Z[r] * q[r, None].astype(np.float32)).T @ Z[r], Z[r].T @ (y[r] - p[r])) for i, r in rows_of.items()}
    def learn(h, without):
        use = [sums[h, c] for c in range(5) if c != without]
        return np.linalg.solve(sum(s[0] for s in use) + 60 * np.eye(Z.shape[1]), sum(s[1] for s in use))
    for (h, c), r in rows_of.items():
        own_half[r], other_half[r] = Z[r] @ learn(h, c), Z[r] @ learn(1 - h, c)
print(f"{Z.shape[1]} value columns | {time.time() - T0:.0f} s")
del Z'''),
C('''G = np.column_stack([A[:, SMALL_15], np.ones(n)]).astype(float)
Gq = G * q[:, None]
GG = Gq.T @ G

def preference(v, skip=None):
    """skip: the column of the file itself, if it is one of the 65"""
    keep = np.array([j for j in range(G.shape[1]) if j != skip])
    w = np.zeros(G.shape[1])
    w[keep] = np.linalg.solve(GG[np.ix_(keep, keep)], (Gq.T @ v)[keep])
    t = q * (v - G @ w) * (other_half - own_half)           # only what our other columns do not explain
    return t.sum() / np.sqrt((t ** 2).sum())

W = A[:, own].astype(float)
def jump_of(v):
    """the jump of section 5"""
    total = 0
    for k in range(5):
        r, h = np.where(fold == k)[0], half[fold == k] == 0
        P = np.column_stack([np.ones(len(r)), W[r], W[r] ** 2, W[r][:, 2] ** 3])
        rest = v[r] - P @ np.linalg.lstsq(P, v[r], rcond=None)[0]
        for u in (rest, rest * W[r][:, 2]):
            total += (u[h].mean() - u[~h].mean()) ** 2 / (u[h].var() / h.sum() + u[~h].var() / (~h).sum())
    return total

new_files = {"TabM on a GAM": A[:, names.index("anshuman:gam_tabm")], "ResMLP on a GAM": A[:, names.index("anshuman:gam_resmlp")]}
new_files |= {f"public stack {k}": by_fold(v, before) for k, v in public_oof.items()}
seen = {"5 folds": [preference(G[:, i], skip=i) for i in range(65)],
        "10 folds": [preference(v.astype(float)) for v in left_out.values()],
        "new files": [preference(v.astype(float)) for v in new_files.values()]}
del G, Gq

print(f"{'':<20}{'CV alone':>10}{'preference':>13}{'jump':>7}")
for (k, v), z in zip(new_files.items(), seen["new files"]):
    print(f"{k:<20}{cv(v):>10.6f}{z:>13.1f}{jump_of(v.astype(float)):>7.0f}")
for k in ("5 folds", "10 folds"):
    print(f"{len(seen[k])} files with {k}: preference {min(seen[k]):.1f} to {max(seen[k]):.1f}")
print(f"{time.time() - T0:.0f} s")'''),
C('''import matplotlib.pyplot as plt
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#a8a8a8"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "ytick.left": False, "figure.dpi": 110})

fig, ax = plt.subplots(figsize=(8.5, 2.7))
ax.grid(axis="x", color=GRID, linewidth=1)
ax.set_axisbelow(True)
wobble = np.random.default_rng(0)
for i, (k, color) in enumerate({"5 folds": GREY, "10 folds": ORANGE, "new files": BLUE}.items()):
    v = np.array(seen[k])
    height = np.linspace(-0.27, 0.27, len(v)) if len(v) < 10 else wobble.uniform(-0.16, 0.16, len(v))
    ax.scatter(v, 2 - i + height, s=52, color=color, edgecolor="white", linewidth=1.2, zorder=3)
ax.set_yticks([2, 1, 0], [f"{len(seen['5 folds'])} files, 5 folds", f"{len(seen['10 folds'])} files, 10 folds", "4 new files"])
ax.set_ylim(-0.5, 2.5)
ax.set_xlabel("preference for the answers of the other half (standard errors)")
ax.set_title("Which files have seen the answers?", loc="left", fontsize=12)
plt.tight_layout()
plt.show()'''),
M("""## 10 · Choose the penalties without looking at the scored fold
The same method as in notebook 05. For each fold, the other four folds choose the penalties (log-loss) and the weights, then the fold is scored. Two more splits (seeds 7 and 17) check that the gain does not belong to one split."""),
change(old[18], ("self.H, self.c = quadratic(self.X)", "self.H, self.c = quadratic(self.X)"), ('"""t: log penalty of the five families, then the extra for every 0.001 AUC below the best model"""', '"""t: log penalty of every family, then the extra for every 0.001 AUC below the best model"""'), ("t[5] * self.weak", "t[-1] * self.weak"),
("t = np.r_[np.full(5, np.log(100.0)), 0]\n        best, step = loss(t), np.r_[np.full(5, 1.6), 0.4]", "F = len(FAMILIES)\n        t = np.r_[np.full(F, np.log(100.0)), 0]\n        best, step = loss(t), np.r_[np.full(F, 1.6), 0.4]"), ("for j in range(6):", "for j in range(F + 1):"),
("    def __init__(self, used, flat):\n        self.X, self.used, self.flat = A[:, used], used, flat       # flat: the one penalty used before\n", "    def __init__(self, used):\n        self.X, self.used = A[:, used], used\n"),
("small_stack, wide_stack = Stack(SMALL, 1 / 0.01), Stack(WIDE, 1 / 0.003)", "STACK = {\"file 15\": [Stack(SMALL_15), Stack(WIDE_15)], \"file 17\": [Stack(SMALL), Stack(WIDE)]}")),
C('''rows = {k: np.zeros((3, 5)) for k in ("file 15, small", "file 15, wide", "file 15, mean of the two", "file 17, small", "file 17, wide", "file 17, mean of the two")}
chosen = {}
for i, number in enumerate(SPLITS):
    for k in range(5):
        r, groups = number == k, part[i] != k
        folds = [groups & (part[i] == j) for j in range(5) if j != k]
        for file, pair in STACK.items():
            total = 0
            for name, st in zip(("small", "wide"), pair):
                t = st.choose(groups, folds)
                if i == 0:
                    chosen[file, name, k] = t
                v = st.X[r] @ st.weights(groups, st.penalty(t))
                rows[f"{file}, {name}"][i, k] = roc_auc_score(y[r], v)
                total = total + v
            rows[f"{file}, mean of the two"][i, k] = roc_auc_score(y[r], total)

first = rows["file 15, mean of the two"]
print("gain over file 15 in 0.00001 AUC, and folds that got better\\n")
print(f"{'':<28}{'CV':>8}   our split      seed 7       seed 17")
for k, v in rows.items():
    gain = (v - first) * 1e5
    print(f"{k:<28}{v[0].mean():.6f}" + "".join(f"  {x.mean():+5.2f} {(x > 0).sum()}/5 " for x in gain))
print(f"\\n{time.time() - T0:.0f} s")'''),
M("""## 11 · Final fit: file 17
The penalties are chosen once more, now with all five folds. The last fit is an exact logistic regression on all train rows."""),
change(old[21], ('for name, st in (("small", small_stack), ("wide", wide_stack)):', 'for name, st in zip(("small", "wide"), STACK["file 17"]):'), ("chosen[name, k]", 'chosen["file 17", name, k]'), ("file 15, exact CV", "file 17, exact CV"), ('write(tst, "submission_15_family_penalties.csv")', 'write(tst, "submission_17_two_gam_networks.csv")')),
M("""## 12 · File 18: how much of the public stacks?
Both public stacks get the values of file 17 and keep their own order, then all three are mixed as log-odds. The two stacks always share their part equally.

There is only one number to choose, the share. To test the choice, four folds choose it and the fifth is scored."""),
C('''public = np.mean([by_fold(v, oof) for v in public_oof.values()], axis=0)
public_tst = np.mean([same_values(v, tst) for v in public_test.values()], axis=0)
SHARES = np.arange(0, 1.01, 0.1)
auc = np.array([[roc_auc_score(y[fold == k], ((1 - s) * oof + s * public)[fold == k]) for k in range(5)] for s in SHARES])
gain = (auc - auc[0]) * 1e5                                             # over file 17

pick = [np.delete(auc, k, axis=1).mean(1).argmax() for k in range(5)]
honest = np.array([auc[s, k] for k, s in enumerate(pick)])
print("share chosen by the other four folds:", ", ".join(f"{SHARES[s]:.0%}" for s in pick))
print(f"honest CV {honest.mean():.6f} | gain over file 17 {(honest - auc[0]).mean() * 1e5:+.1f}, better in {(honest > auc[0]).sum()} of 5 folds")

SHARE = 0.7
fig, ax = plt.subplots(figsize=(8.5, 3.6))
ax.grid(axis="y", color=GRID, linewidth=1)
ax.set_axisbelow(True)
ax.plot(SHARES * 100, gain, color="#c9c9c9", linewidth=1.5)
ax.plot(SHARES * 100, gain.mean(1), color=BLUE, linewidth=2.5, zorder=3)
ax.axvline(SHARE * 100, color=SOFT, linewidth=1.5, linestyle=(0, (6, 4)))
ax.annotate(f"used: {SHARE:.0%}", (SHARE * 100, 0), xytext=(-6, 4), textcoords="offset points", ha="right", color=SOFT)
ax.annotate("mean", (100, gain[-1].mean()), xytext=(6, 0), textcoords="offset points", va="center", fontweight="bold")
ax.annotate("grey: one\\nfold each", (100, gain[-1].max()), xytext=(6, 0), textcoords="offset points", va="center", color=SOFT)
ax.yaxis.set_major_locator(plt.MultipleLocator(5))
ax.set_xlim(0, 100)
ax.set_ylim(bottom=0)
ax.set_xlabel("share of the two public stacks (%)")
ax.set_ylabel("gain over file 17 (0.00001 AUC)")
ax.set_title("File 17 mixed with the public stacks", loc="left", fontsize=12)
plt.tight_layout()
plt.show()'''),
C('''mix, mix_tst = (1 - SHARE) * oof + SHARE * public, (1 - SHARE) * tst + SHARE * public_tst
print(f"file 18, CV {cv(mix):.6f}")
write(mix_tst, "submission_18_mix_with_public_stacks.csv")'''),
change(old[24], ("""**Stacks in file 16:** [dhananjayk2609](https://www.kaggle.com/code/dhananjayk2609/s6e12-who-leaves-staircase-honest-stack), [firefox0331](https://www.kaggle.com/code/firefox0331/s6e12-nested-cv-stack-picked-by-cv), [next2060](https://www.kaggle.com/code/next2060/s6e12-adding-public-oofs-which-gains-are-real).""",
"""**New here, by anshumansingh001, both CC0:** the two networks from [s6e12-endgame-r383-r385](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-r383-r385) and the two stacks (375v2, Arm 1, 16u and 22u) from [s6e12-endgame-final-375v2-and-380](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-final-375v2-and-380).""")) ]
same = os.path.join(HERE, "same06.txt"); cells[0].source = cells[0].source.replace("@@SAME@@", "\n" + open(same).read().strip() + "\n" if os.path.exists(same) else "")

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
