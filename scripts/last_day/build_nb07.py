"""Notebook of file 19, the one fitted to the public leaderboard.
python build_nb07.py          writes the notebook without outputs (again = overwrite it)
python build_nb07.py text     changes only the text cells of the finished notebook, keeps the outputs
last_day/score19.txt holds the public score for the title table, once it is known"""
import os, sys
import nbformat as nf
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "../../notebooks/07_fitted_to_the_public_leaderboard.ipynb")
M, C = nf.v4.new_markdown_cell, nf.v4.new_code_cell
score = os.path.join(HERE, "score19.txt"); score = open(score).read().strip() if os.path.exists(score) else ""

cells = [M(f"""# S6E12 · File 19 · fitted to the public leaderboard
Will an employee leave the company? The metric is ROC AUC.

**This file is not a final.** The files above 0.84 are not better models. They are rankings fitted to the public scores of about 1,000 submissions. This notebook rebuilds the best public one and corrects it with the public scores of our own 18 files.

| File | Public |
|---|---:|
| `18_mix_with_public_solus`, our final | 0.83920 |
| best public file on 31 December | 0.84630 |
| `19_fitted_to_public_lb` | {score} |"""),
M("""## 1 · Data
- three rankings by sameershaikh27
- a grid of log-odds and five fitted rankings by fujunhao919
- our 18 submissions with their public scores"""),
C('''import time
from hashlib import sha256
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy.special import ndtri

T0 = time.time()
ROOT = next(p for p in (Path("/kaggle/input"), Path("data"), Path("../input")) if p.exists())

def folder(name):
    """The folder of a dataset, wherever Kaggle puts it"""
    return next(p for p in ROOT.glob(f"**/{name}") if p.is_dir())

DATA, RANKS, FITS, OURS = map(folder, ("playground-series-s6e12", "s6e12-dec23-best-posterior-checkpoint", "s6e12-five-rank-fits", "s6e12-our-files"))
ids = pd.read_csv(DATA / "test.csv", usecols=["id"])["id"].to_numpy()
n = len(ids)

def read(path):
    d = pd.read_csv(path).sort_values("id")
    assert np.array_equal(d["id"], ids)
    return d["attrition"].to_numpy(float)

def rank(a):
    return np.argsort(np.argsort(a, kind="stable"), kind="stable")

def digest(r):
    """A checksum of the order of the rows"""
    return sha256(np.argsort(r).astype("<i4").tobytes()).hexdigest()

PUBLIC = {"01_stack": 0.83778, "02_public16_ours": 0.83861, "03_stack46": 0.83886, "04_stack100": 0.83881, "05_stack100_tokens": 0.83879,
          "06_clean74": 0.83885, "07_small4_alone": 0.83844, "08_own_only": 0.83852, "09_clean62": 0.83888, "10_wide122": 0.83887,
          "11_clean62_reader3": 0.83890, "12_wide122_reader3": 0.83888, "13_clean62_readers": 0.83897, "14_wide122_readers": 0.83893,
          "15_family_penalties": 0.83899, "16_blend_three_public_stacks": 0.83898, "17_two_gam_networks": 0.83903, "18_mix_with_public_solus": 0.83920}
ours = {k: read(OURS / "submissions" / f"{k}.csv") for k in PUBLIC}
print(f"{n:,} test rows, {len(ours)} of our own files")'''),
M("""## 2 · The best public file
Four people built it on each other: two rankings averaged (akibshaikh07), a step away from a third one (angjustinl), a small tilt (actuallyhrishi). The checksum is the one they published."""),
C('''r36, r38, r40 = [rank(read(RANKS / f"v{v}.csv")) for v in (12, 14, 16)]        # dataset versions 12, 14 and 16
fits = np.load(FITS / "five_fits.npz")
five = np.mean([fits[k] for k in ("low", "main", "high", "orig", "flat")], axis=0)
grid = np.sort(five)                                                          # log-odds, from the lowest to the highest rank

z = ndtri((np.arange(n) + 0.5) / n)
middle = np.lexsort((r36, z[r36] + z[r40])).argsort()
away = grid[middle] - grid[r38]
top = grid[rank(grid[middle] + 4 * away + 0.25 * (grid[r40] - grid[r36]))]     # the 0.84630 file, as log-odds
assert digest(rank(top)) == "5eda6f3ee117d41f2c41e73da9602cf55b28d33390422c70effc9c04a9497ed6"
print("rebuilt, same order as the published file")'''),
M("""## 3 · Score a ranking without the answers
A test row is a public Yes with chance `u`, a public No with chance `v`, or it belongs to the hidden part. The expected public AUC of a ranking is then a sum over all pairs of rows.

The top file is a set of log-odds, so it gives a first `u` and `v`. If it is right, it must also explain the scores of our own files."""),
C('''def chance(score):
    return 1 / (1 + np.exp(-score))

def places(order, u, v):
    """For every row: share of No-weight below it, share of Yes-weight above it"""
    uo, vo = u[order], v[order]
    below, above = np.empty(n), np.empty(n)
    below[order] = (np.cumsum(vo) - vo / 2) / vo.sum()
    above[order] = 1 - (np.cumsum(uo) - uo / 2) / uo.sum()
    return below, above

def expected_auc(score, u, v):
    order = np.argsort(score, kind="stable")
    uo, vo = u[order], v[order]
    return (uo * (np.cumsum(vo) - vo / 2)).sum() / (uo.sum() * vo.sum())

def belief(score, yes=0.1779):
    """Chances from log-odds, moved so that the share of Yes is right"""
    shift = 0.0
    for _ in range(30):
        q = chance(score + shift)
        shift -= (q.mean() - yes) / (q * (1 - q)).mean()
    return q

q = belief(top)
table = pd.DataFrame({"real public": pd.Series(PUBLIC), "expected": pd.Series({k: expected_auc(a, q, 1 - q) for k, a in ours.items()})})
miss = (table["real public"] - table["expected"]) * 1e5
table["miss (0.00001)"] = miss.round(1)
print(table.round({"expected": 6}).to_string())'''),
C('''INK, SOFT, GRID, BLUE, GREY = "#191919", "#666666", "#e6e6e6", "#257de0", "#a8a8a8"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "ytick.left": False, "figure.dpi": 110})

fig, ax = plt.subplots(figsize=(8.5, 4.6))
ax.grid(axis="x", color=GRID, linewidth=1)
ax.set_axisbelow(True)
h = np.arange(len(miss))[::-1]
color = np.where(miss.abs() > 4, BLUE, GREY)
ax.hlines(h, 0, miss, color=color, linewidth=2)
ax.scatter(miss, h, s=52, color=color, edgecolor="white", linewidth=1.2, zorder=3)
ax.axvline(0, color=SOFT, linewidth=1)
ax.set_yticks(h, miss.index)
ax.set_xlabel("real public score minus the score the top file expects (0.00001 AUC)")
ax.set_title("What does the top file not know?", loc="left", fontsize=12)
plt.tight_layout()
plt.show()'''),
M("""## 4 · Correct it with known scores
`fit` looks for the smallest change of `u` and `v` that explains every known public score up to rounding. The new ranking is then `log(u / v)`."""),
C('''ROUNDING = 0.29           # typical error of a score with 5 decimals, in 0.00001

def fit(files, scores, q, rounds=5, share=0.2):
    """q: chance of Yes before we look at the scores. share: part of the test rows on the public board"""
    orders = [np.argsort(a, kind="stable") for a in files]
    scores, weight = np.asarray(scores) * 1e5, np.zeros(len(files))
    u, v = share * q, share * (1 - q)
    for _ in range(rounds):
        Y, N, s = np.empty((len(files), n), np.float32), np.empty((len(files), n), np.float32), np.empty(len(files))
        for i, order in enumerate(orders):                      # what one more Yes or No in a row does to every score
            below, above = places(order, u, v)
            s[i] = (u * below).sum() / u.sum()
            Y[i], N[i] = (below - s[i]) / u.sum() * 1e5, (above - s[i]) / v.sum() * 1e5
        both = Y * u + N * v
        cov = ((Y * u) @ Y.T + (N * v) @ N.T - both @ both.T).astype(float)
        step = np.linalg.solve(cov + ROUNDING ** 2 * np.eye(len(files)), scores - s * 1e5 - ROUNDING ** 2 * weight)
        weight += step
        yes, no, hidden = u * np.exp(np.clip(step @ Y, -3, 3)), v * np.exp(np.clip(step @ N, -3, 3)), 1 - u - v
        u, v = yes / (yes + no + hidden), no / (yes + no + hidden)
    return u, v'''),
M("""## 5 · Does the promise hold?
A game on train rows, where the answers are known. 299,867 rows play the test set, 20 % of them the public part. One file is fitted to the public scores of 180 random rankings, like the top files. Then I correct it with the public scores of our files 13, 15, 17 and 18, and compare the promised gain with the real one."""),
C('''train = np.load(OURS / "train_predictions.npz")
y = (pd.read_csv(DATA / "train.csv", usecols=["attrition"])["attrition"] == "Yes").to_numpy()

def play(seed):
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(len(y), n, replace=False))
    yes, public = y[rows], np.zeros(n, bool)
    public[rng.choice(n, n // 5, replace=False)] = True
    real = lambda score, part: expected_auc(score, (part & yes) * 1.0, (part & ~yes) * 1.0)
    shown = lambda files: [round(real(a, public), 5) for a in files]           # 5 decimals, like Kaggle

    start = train["stack_wide"][rows].astype(float)
    random = [(start + 0.45 * rng.normal(size=300)[rng.integers(0, 300, n)]).astype(np.float32) for _ in range(180)]
    u, v = fit(random, shown(random), chance(start), rounds=3)
    fitted = np.log(u / v)

    mine = [train[f"file_{k}"][rows].astype(float) for k in (13, 15, 17, 18)]
    u, v = fit(mine + [fitted], shown(mine + [fitted]), chance(fitted))
    new = np.log(u / v)
    return {"file 18, public": real(mine[3], public), "file 18, hidden": real(mine[3], ~public), "fitted, public": real(fitted, public), "fitted, hidden": real(fitted, ~public),
            "promised gain": (expected_auc(new, u, v) - expected_auc(fitted, u, v)) * 1e5, "real gain": (real(new, public) - real(fitted, public)) * 1e5}

game = pd.DataFrame([play(seed) for seed in range(6)])
print(game.round({**{k: 5 for k in game.columns[:4]}, "promised gain": 1, "real gain": 1}).to_string())
print(f"{time.time() - T0:.0f} s")'''),
C('''fig, ax = plt.subplots(figsize=(4.6, 4.2))
ax.grid(color=GRID, linewidth=1)
ax.set_axisbelow(True)
end = 1.15 * game[["promised gain", "real gain"]].to_numpy().max()
ax.plot([0, end], [0, end], color=SOFT, linewidth=1.5, linestyle=(0, (6, 4)))
ax.annotate("promise kept", (0.7 * end, 0.7 * end), xytext=(-10, 8), textcoords="offset points", ha="right", color=SOFT)
ax.scatter(game["promised gain"], game["real gain"], s=60, color=BLUE, edgecolor="white", linewidth=1.2, zorder=3)
ax.set_xlim(0, end)
ax.set_ylim(min(0, game["real gain"].min() * 1.15), end)
ax.set_xlabel("promised gain (0.00001 AUC)")
ax.set_ylabel("real gain")
ax.set_title("Six games on train rows", loc="left", fontsize=12)
plt.tight_layout()
plt.show()'''),
M("""## 6 · File 19
Known scores: our 18 files, five rankings by fujunhao919, and the nine public steps around the top file.

I fit three times, with 0, 0.5 and 0.9 of the step from file 15 to file 18 added to the start, and take the mean of the three rankings."""),
C('''four, proj, three = [np.load(FITS / f"{k}.npz") for k in ("four_updates", "projected_fits", "three_views")]
damped = 5 * away / (1 + np.abs(away) / np.quantile(np.abs(away), 0.9))
others = [(five, 0.84576), (five + four["change"].mean(0), 0.84605), (proj["center"] + 0.7 * (proj["correction_29"] + proj["correction_30"]) / 2, 0.84622),
          (three["trial"], 0.84622), (three["center"] + 0.8 * three["adjustments"].mean(0), 0.84624),
          (grid[r36], 0.84625), (grid[r38], 0.84625), (grid[middle], 0.84626), (grid[middle] + 0.5 * away, 0.84627), (grid[middle] + 2.5 * away, 0.84629),
          (grid[middle] + 4 * away, 0.84629), (z[middle] + 4 * (z[middle] - z[r38]), 0.84629), (grid[middle] + damped, 0.84628), (top, 0.84630)]
files = list(ours.values()) + [a for a, _ in others]
scores = list(PUBLIC.values()) + [s for _, s in others]

logodds = lambda p: np.log(p / (1 - p))
better = logodds(ours["18_mix_with_public_solus"]) - logodds(ours["15_family_penalties"])
fitted = {}
for part in (0, 0.5, 0.9):
    u, v = fit(files, scores, belief(top + part * better))
    fitted[part] = (np.log(u / v), u, v)
new = np.mean([grid[rank(a)] for a, _, _ in fitted.values()], axis=0)
for part, (_, u, v) in fitted.items():
    print(f"start with {part:.1f} of the step: promised gain over the top file {(expected_auc(new, u, v) - expected_auc(top, u, v)) * 1e5:+.1f}")'''),
C('''out = pd.DataFrame({"id": ids, "attrition": fits["probability_grid"][rank(new)]})
assert out["attrition"].is_unique and out["attrition"].between(0, 1).all()
out.to_csv("submission_19_fitted_to_public_lb.csv", index=False)

sent = OURS / "submissions" / "19_fitted_to_public_lb.csv"
if sent.exists():
    print(f"rank correlation with the file I submitted: {np.corrcoef(rank(read(sent)), rank(new))[0, 1]:.8f}")
print(f"{time.time() - T0:.0f} s")'''),
M("""## 7 · What is it worth on the hidden part?
The hidden rows were never scored, so nobody can fit them. Here is the expected AUC on them if the chances of file 18 are right."""),
C('''p = ours["18_mix_with_public_solus"]
for name, a in (("file 18", p), ("file 17", ours["17_two_gam_networks"]), ("top public file", top), ("file 19", new)):
    print(f"{name:<16} {expected_auc(a, p, 1 - p):.5f}")'''),
M("""## Credits
- Rankings V36, V38 and V40: [sameershaikh27](https://www.kaggle.com/datasets/sameershaikh27/s6e12-dec23-best-posterior-checkpoint), CC0, dataset versions 12, 14 and 16
- Grid, five fits and later updates: [Five Rank Fits](https://www.kaggle.com/datasets/fujunhao919/s6e12-five-rank-fits) by fujunhao919, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), changed here
- Mean of two rankings: [akibshaikh07](https://www.kaggle.com/code/akibshaikh07/s6e12-employee-attrition-0-84626-lb-27th-pos). Step: [angjustinl](https://www.kaggle.com/code/angjustinl/s6e12-0-84629-lb-beyond-the-rank-midpoint). Tilt: [actuallyhrishi](https://www.kaggle.com/code/actuallyhrishi/s6e12-0-84630-lb-v40-rank-tilt)
- The idea of fitting a ranking to known public scores: [NARWHAL](https://www.kaggle.com/code/omralinovtllama/s6e12-the-geometry-of-1-069-rankings-lb-0-8462) by omralinovtllama and [megayak](https://www.kaggle.com/code/megayak/s6e12-per-value-te-glm-boosted-shallow-trees)
- File 18 is 70 % the work of [anshumansingh001](https://www.kaggle.com/anshumansingh001)""")]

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
