"""49 per-value rates: exact value of every column, whole part and first decimal of every float. Rates come from the other four folds only; test uses all train rows."""
from fast import *
tr, te = pd.read_csv(R + "data/train.csv", dtype=str, keep_default_na=False), pd.read_csv(R + "data/test.csv", dtype=str, keep_default_na=False)
F = [c for c in te.columns if c != "id"]; keys = {}
for c in F:
    a, b = tr[c], te[c]; keys[c] = (a, b)
    if a.str.contains(".", regex=False).all():
        keys[c + "|whole"] = (a.str.split(".").str[0], b.str.split(".").str[0]); keys[c + "|decimal"] = (a.str.split(".").str[1], b.str.split(".").str[1])
def rate(k, yy, M=50):
    g = np.bincount(k, yy, minlength=K), np.bincount(k, minlength=K); p = yy.mean(); r = (g[0] + M * p) / (g[1] + M); return np.log(r / (1 - r))
O, T, names = [], [], []
for c, (a, b) in keys.items():
    u, k = np.unique(np.r_[a.to_numpy(), b.to_numpy()], return_inverse=True); K = len(u); ka, kb = k[:n], k[n:]; o = np.empty(n)
    for f in range(5): q = fold == f; o[q] = rate(ka[~q], y[~q])[ka[q]]
    t = rate(ka, y)[kb]; mu, sd = o.mean(), o.std() + 1e-9; O.append(((o - mu) / sd).astype(np.float32)); T.append(((t - mu) / sd).astype(np.float32)); names.append("te:" + c)
np.savez(R + "st/te.npz", O=np.stack(O, 1), T=np.stack(T, 1), names=np.array(names)); print(len(names), "rate columns", [f"{x[3:]}:{auc(O[i]):.3f}" for i, x in enumerate(names)][:12])
