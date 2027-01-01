"""Notebook of files 20 and 21, a late submission with 51 GPT-2 readers. Sections 1 to 6 are the ones of notebook 05.
python build_nb08.py          writes the notebook without outputs
python build_nb08.py text     changes only the text cells of the finished notebook, keeps the outputs"""
import os, sys
import nbformat as nf
HERE = os.path.dirname(os.path.abspath(__file__)); BEFORE = os.path.join(HERE, "../last_day"); OUT = os.path.join(HERE, "../../notebooks/08_fifty_one_gpt2_readers.ipynb")
M, C = nf.v4.new_markdown_cell, nf.v4.new_code_cell
g = {"__file__": os.path.join(BEFORE, "build_nb06.py"), "__name__": "part"}; exec(open(os.path.join(BEFORE, "build_nb06.py")).read().split("\nnb = nf.v4.new_notebook")[0], g); nb05, nb06 = g["old"], g["cells"]
def change(cell, *pairs):
    s = cell.source
    for a, b in pairs: assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
    return (C if cell.cell_type == "code" else M)(s)
def between(s, a, b): i = s.index(a); return s[i:s.index(b, i)]

cells = [M("""# S6E12 · Files 20 and 21 · 51 GPT-2 readers, a late submission
Will an employee leave the company? The metric is ROC AUC.

The second TPU run ended after the deadline. It brought 32 more GPT-2 readers, each with its own column order. Here the stack gets the mean of all 51 readers instead of 19. Everything else stays as in notebook 06.
@@RESULT@@
**The rule was fixed before the run:** one mean of all complete readers, and it counts as better if it gains at least 0.00001 AUC in file 13 and helps in 4 of 5 folds.

Sections 1 to 6 are the same as in notebooks 05 and 06.""")]
cells += nb05[1:13]

cells += [M("""## 7 · 51 readers instead of 19
Each reader is a GPT-2 that reads the columns in one fixed order. The first run trained orders 0 to 18, the second one orders 50 to 81. Same recipe, same five folds."""),
C('''def column(oof, tst):
    add("new", oof, tst)
    return A_new.pop("new"), B_new.pop("new")

A_new, B_new = {}, {}
table, table_test = A, B            # the 122 columns
A, B = A_new, B_new                 # `add` writes here

z = np.load(folder("s6e12-distilgpt2-two-readings") / "distil_gpt2.npz")
distil = column(z["oof"], np.mean([z[f"test_{k}"] for k in range(5)], axis=0))

def readers(run, count):
    z = np.load(folder(run) / "gpt2_orders.npz")
    done = z["done"].all(axis=1)        # readers with all five folds
    assert done.sum() in (count, 1)     # 1: a small file that holds only the mean of the readers
    return z["oof"][done], z["test"][done], count

runs = [readers("s6e12-many-readers", 19), readers("s6e12-gpt2-new-orders-tpu", 32)]
size = np.array([r[2] for r in runs])
gpt19 = column(*[v.mean(0) for v in runs[0][:2]])
gpt51 = column(*[np.average([r[i].mean(0) for r in runs], axis=0, weights=size) for i in (0, 1)])

z = np.load(folder("s6e12-many-readers") / "small_networks.npz")
small = column(z["oof"].mean(0), z["test"].mean(0))

NETS = folder("s6e12-endgame-r383-r385") / "r383"
tabm, resmlp = [column(np.load(NETS / f"383_clean_gam_offset_{k}_3s_oof.npy"), np.load(NETS / f"383_clean_gam_offset_{k}_3s_test.npy"))
                for k in ("tabm_k16", "plr_swiglu_resmlp")]

new = [distil, gpt19, gpt51, small, tabm, resmlp]
A = np.column_stack([table] + [v[0] for v in new])
B = np.column_stack([table_test] + [v[1] for v in new])
names += ["ours:distilgpt2_reader", "ours:gpt2_19_readers", "ours:gpt2_51_readers", "ours:small_28_networks", "anshuman:gam_tabm", "anshuman:gam_resmlp"]
del table, table_test, z

print(f"{'':<12}readers   one reader alone     their mean")
for name, (v, _, count) in zip(("first run", "second run"), runs):
    one = [cv(u) for u in v]
    print(f"{name:<12}{count:>7}   {min(one):.5f} - {max(one):.5f}   {cv(v.mean(0)):>10.5f}")
print(f"{'both':<12}{size.sum():>7}{cv(gpt51[0]):>33.5f}\\n\\n{time.time() - T0:.0f} s")'''),
C('''import matplotlib.pyplot as plt
INK, SOFT, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "ytick.left": False, "figure.dpi": 110})

single = np.concatenate([r[0] for r in runs])
if len(single) == size.sum():                   # needs the single readers, not only the two means
    total, curve = np.zeros(n), []
    for v in single:
        total += v
        curve.append(cv(total))
    x = np.arange(1, len(curve) + 1)
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.plot(x, curve, color=BLUE, linewidth=2.5)
    ax.axvline(size[0], color=SOFT, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.annotate("second run", (size[0], curve[0]), xytext=(6, 4), textcoords="offset points", color=SOFT)
    for k, place in ((1, (9, -2)), (size[0], (8, -16)), (size.sum(), (-16, 9))):
        ax.scatter(k, curve[k - 1], s=46, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(f"{curve[k - 1]:.5f}", (k, curve[k - 1]), xytext=place, textcoords="offset points", fontweight="bold")
    ax.set_xlim(0, size.sum() + 3)
    ax.set_xlabel("number of readers in the mean")
    ax.set_ylabel("CV")
    ax.set_title("The mean of the first k readers", loc="left", fontsize=12)
    plt.tight_layout()
    plt.show()
del single'''),
M("""## 8 · Families
The same families and the same two tables as in notebook 06, 67 and 127 columns. Each table exists twice: with the mean of 19 readers and with the mean of 51."""),
change(nb06[16], (between(nb06[16].source, "is_new = fam", "score = np.array"), """def without(used, name):
    return used[used != names.index(name)]

TABLES = {"19 readers": [without(v, "ours:gpt2_51_readers") for v in (SMALL, WIDE)],
          "51 readers": [without(v, "ours:gpt2_19_readers") for v in (SMALL, WIDE)]}
SMALL, WIDE = TABLES["51 readers"]
assert all([len(v) for v in pair] == [67, 127] for pair in TABLES.values())

"""), ("{(fam[SMALL] == f).sum():>6}{(fam == f).sum():>7}", "{(fam[SMALL] == f).sum():>6}{(fam[WIDE] == f).sum():>7}")),
M("""## 9 · Does it help?
For each fold, the other four folds choose the penalties (log-loss) and the weights, then the fold is scored. Two more splits (seeds 7 and 17) check that the gain does not belong to one split.

`file 13` is the stack of the rule: 65 columns, one penalty for all, without the two public networks."""),
change(nb06[22], ('STACK = {"file 15": [Stack(SMALL_15), Stack(WIDE_15)], "file 17": [Stack(SMALL), Stack(WIDE)]}', """def one_penalty(st, groups):
    \"\"\"file 13: no public networks, the same penalty for every column\"\"\"
    keep = np.where(fam[st.used] != "gam_net")[0]
    w = np.zeros(len(st.used))
    w[keep] = np.linalg.solve(st.H[groups].sum(0)[np.ix_(keep, keep)] + 100 * np.eye(len(keep)), st.c[groups].sum(0)[keep])
    return w

STACK = {k: [Stack(v) for v in pair] for k, pair in TABLES.items()}""")),
C('''KINDS = ("file 13", "file 17, small table", "file 17, wide table", "file 17, mean of both")
auc = {(kind, k): np.zeros((3, 5)) for kind in KINDS for k in STACK}
honest = {k: np.zeros(n) for k in STACK}                    # our split, both tables together
chosen = {}
for i, number in enumerate(SPLITS):
    for k in range(5):
        r, groups = number == k, part[i] != k
        folds = [groups & (part[i] == j) for j in range(5) if j != k]
        for which, pair in STACK.items():
            auc["file 13", which][i, k] = roc_auc_score(y[r], pair[0].X[r] @ one_penalty(pair[0], groups))
            total = 0
            for kind, st in zip(KINDS[1:3], pair):
                t = st.choose(groups, folds)
                if i == 0:
                    chosen[which, kind, k] = t
                v = st.X[r] @ st.weights(groups, st.penalty(t))
                auc[kind, which][i, k] = roc_auc_score(y[r], v)
                total = total + v / 2
            auc[KINDS[3], which][i, k] = roc_auc_score(y[r], total)
            if i == 0:
                honest[which][r] = total

print("gain of 51 readers over 19 in 0.00001 AUC, and folds that got better\\n")
print(f"{'':<24}{'19 readers':>11}{'51 readers':>12}    our split      seed 7       seed 17")
for kind in KINDS:
    a, b = auc[kind, "19 readers"], auc[kind, "51 readers"]
    print(f"{kind:<24}{a[0].mean():>11.6f}{b[0].mean():>12.6f}  " + "".join(f"  {v.mean():+5.2f} {(v > 0).sum()}/5 " for v in (b - a) * 1e5))
print(f"\\n{time.time() - T0:.0f} s")'''),
M("""## 10 · Final fit: file 20
The same as file 17, with 51 readers. The penalties are chosen once more with all five folds, then an exact logistic regression is fitted on all train rows."""),
change(nb06[25], ('for name, st in zip(("small", "wide"), STACK["file 17"]):', 'for name, kind, st in zip(("small", "wide"), KINDS[1:3], STACK["51 readers"]):'), ('chosen["file 17", name, k]', 'chosen["51 readers", kind, k]'), ("file 17, exact CV", "file 20, exact CV"),
       ('write(tst, "submission_17_two_gam_networks.csv")', 'write(tst, "submission_20_own_stack_51_readers.csv")')),
M("""## 11 · File 21: the mix with the two public stacks
The same as file 18: 30 % our stack, 70 % the two public stacks by [anshumansingh001](https://www.kaggle.com/anshumansingh001). The share was chosen in notebook 06 and is not chosen again."""),
C(between(nb06[18].source, "def same_values", "PUBLIC = folder") + '''PUBLIC = folder("s6e12-endgame-final-375v2-and-380")
STACKS = [PUBLIC / f"375v2_{k}" / f"375v2_Track_{k}_Arm1_Anchor_Plus_361v3_BlendMT" for k in ("16u", "22u")]
public_oof, public_test = [[np.load(f"{f}_{k}.npy").ravel() for f in STACKS] for k in ("oof", "test")]
SHARE = 0.7

def mixed(ours):
    return (1 - SHARE) * ours + SHARE * np.mean([by_fold(v, ours) for v in public_oof], axis=0)

fold_auc = {k: np.array([roc_auc_score(y[fold == j], mixed(v)[fold == j]) for j in range(5)]) for k, v in honest.items()}
gain = (fold_auc["51 readers"] - fold_auc["19 readers"]) * 1e5
for k, v in fold_auc.items():
    print(f"mix with {k}: CV {v.mean():.6f}")
print(f"gain {gain.mean():+.2f}, better in {(gain > 0).sum()} of 5 folds\\n")

mix_tst = (1 - SHARE) * tst + SHARE * np.mean([same_values(v, tst) for v in public_test], axis=0)
print(f"file 21, exact CV {cv(mixed(oof)):.6f}")
write(mix_tst, "submission_21_mix_51_readers.csv")'''),
change(nb06[29], ("**New here, by anshumansingh001, both CC0:**", "**By anshumansingh001, both CC0:**"))]
result = os.path.join(HERE, "result08.txt"); cells[0].source = cells[0].source.replace("@@RESULT@@", "\n" + open(result).read().strip() + "\n" if os.path.exists(result) else "")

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
nf.write(nb, OUT); print(os.path.basename(OUT), len(nb.cells), "cells")
