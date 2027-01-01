"""Numbers behind the README figures. Reads the working folder (8.7 GB, not in the repository) and writes figures/numbers.json: only counts, rates and scores.
python measure.py [working folder] [private ranking made by shakeup/get_private.py]"""
import sys, json, glob
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
HERE = Path(__file__).resolve().parent
W = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent
PRIVATE = Path(sys.argv[2]) if len(sys.argv) > 2 else W / "shakeup/private.json"
out = {}

train = pd.read_csv(W / "data/train.csv")
y = (train["attrition"] == "Yes").to_numpy()
fold = np.empty(len(y), int)
for k, (_, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
    fold[b] = k
ROWS = [np.where(fold == k)[0] for k in range(5)]


def cv(s):
    """Mean AUC of the five folds."""
    r = []
    for b in ROWS:
        q, p = y[b][np.argsort(s[b], kind="stable")], y[b].sum()
        r.append(((np.flatnonzero(q) + 1).sum() - p * (p + 1) / 2) / (p * (len(b) - p)))
    return float(np.mean(r))


# share of leavers along the strongest columns, in ten groups of about equal size
out["share_yes"], out["rows"] = float(y.mean()), len(y)
out["rates"] = {}
for c in ["engagement_score", "burnout_score", "manager_support_score", "work_life_balance_score", "overtime_hours_per_week", "salary_hike_pct"]:
    g = pd.DataFrame({"x": train[c], "y": y}).groupby(pd.qcut(train[c], 10, duplicates="drop"), observed=True)
    out["rates"][c] = [[round(float(a), 3), round(float(b), 4), int(n)] for a, b, n in zip(g["x"].mean(), g["y"].mean(), g["y"].size())]

# twenty equal groups of rows, ordered by the prediction of file 18 for rows it did not see
s = np.load(W / "last_day/f18.npz")["oof"]
group = np.empty(len(y), int)
group[np.argsort(s, kind="stable")] = np.arange(len(y)) * 20 // len(y)
out["groups"] = [round(float(y[group == g].mean()), 4) for g in range(20)]
out["cv_18"] = cv(s)

# mean of k networks: ten random draws for every k
rng = np.random.default_rng(0)
a, b = (np.load(W / f"seq/{d}/gpt2_orders.npz") for d in ("out1", "out3"))
gpt2 = np.concatenate([z["oof"][z["done"].all(1)] for z in (a, b)])
small = np.load(W / "seq/out1/small_networks.npz")["oof"]
out["curves"] = {}
for name, O, ks in (("gpt2", gpt2, [1, 2, 3, 4, 6, 8, 12, 19, 28, 40, 51]), ("small", small, [1, 2, 3, 4, 6, 8, 12, 19, 28])):
    score = {k: [] for k in ks}
    for _ in range(10):
        order, total, done = rng.permutation(len(O)), np.zeros(len(y)), 0
        for k in ks:
            if k == len(O) and score[k]:
                continue
            total += O[order[done:k]].sum(0)
            done = k
            score[k].append(cv(total))
    out["curves"][name] = [[k, round(float(np.mean(v)), 6), round(float(min(v)), 6), round(float(max(v)), 6)] for k, v in score.items()]

# one employee as GPT-2 reads it: the evidence of every column, mean of the readers of the first run
z = np.load(W / "seq/out1/gpt2_by_column.npz")
E = z["oof"].astype(float)
print("evidence of all columns against the score of the readers, correlation", np.corrcoef(E.sum(1), a["oof"][a["done"].all(1)].mean(0))[0, 1].round(4))
i = 1
cols = [str(c) for c in z["columns"]]
out["employee"] = {"label": str(train["attrition"][i]), "columns": [[c, str(train[c][i]), round(float(v), 3)] for c, v in zip(cols, E[i])],
                   "score": round(float(E[i].sum()), 3), "higher_than": round(float((E.sum(1) < E[i].sum()).mean()), 4)}

# public and private score of every team, without names
pub = pd.read_csv(glob.glob(str(W / "after/lb/*publicleaderboard*.csv"))[0], encoding="utf-8-sig").drop_duplicates("TeamId").set_index("TeamId")["Score"].astype(float)
prv = pd.Series({t: float(s) for t, _, s in json.load(open(PRIVATE)) if s not in (None, "")})
both = pd.concat([pub, prv], axis=1, join="inner").dropna()
both.columns = ["public", "private"]
out["teams"] = sorted(both.round(5).values.tolist(), key=lambda t: -t[1])
print(len(pub), "teams on public,", len(prv), "on private,", len(both), "in both")
json.dump(out, open(HERE.parents[1] / "figures/numbers.json", "w"), separators=(",", ":"))
