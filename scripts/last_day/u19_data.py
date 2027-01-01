"""Do the raw inputs themselves differ between the 10-fold halves (seed 42)? Chi-square per column, inside each of our folds, against random halves and other seeds."""
import sys; from gate13 import *; import pandas as pd; from sklearn.model_selection import StratifiedKFold; from scipy.stats import chi2; t0 = time.time()
tr = pd.read_csv([os.path.join(r, x) for r, _, fs in os.walk(R + "data") for x in fs if x == "train.csv"][0]); print(tr.shape, list(tr.columns)[:30], flush=True)
def ten(seed, parts=10):
    f = np.zeros(n, int)
    for k, (_, b) in enumerate(StratifiedKFold(parts, shuffle=True, random_state=seed).split(y, y)): f[b] = k
    return f
H = {"seed 42": ten(42) % 2 == 0, "random": np.random.default_rng(1).random(n) < .5, "seed 7": ten(7) % 2 == 0}
def test(code, h):
    s = d = 0
    for k in range(5):
        r = fold == k; a = np.bincount(code[r & h], minlength=code.max() + 1).astype(float); b = np.bincount(code[r & ~h], minlength=code.max() + 1).astype(float); t = a + b; q = t >= 20; ea = t * a.sum() / t.sum(); eb = t * b.sum() / t.sum(); s += ((a - ea)[q] ** 2 / ea[q] + (b - eb)[q] ** 2 / eb[q]).sum(); d += q.sum() - 1
    return s, d, chi2.sf(s, d)
cols = [c for c in tr if c not in ("id", "attrition")]; C = {c: pd.factorize(tr[c])[0] for c in cols}; C["id last digit"] = (tr.id % 10).to_numpy(); C["label"] = y
print(f"{'':<34}" + "".join(f"{k:>26}" for k in H))
for c, v in C.items(): print(f"{c:<34}" + "".join("{:>12.0f}/{:<5.0f} p {:<6.2g}".format(*test(v, h)) for h in H.values()), flush=True)
print("%.0f s" % (time.time() - t0))
