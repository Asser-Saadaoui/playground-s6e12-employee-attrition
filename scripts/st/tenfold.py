"""Which members were made with 10 folds? The 10-fold split (seed 42) cuts every 5-fold part into two halves. A 5-fold file has one model per part, so its two halves behave alike; a 10-fold file has two models, so mean and scale jump between the halves."""
from clean import *
p = R + "st/f10.npy"
if not os.path.exists(p):
    g = np.zeros(n, np.int8)
    for k, (_, b) in enumerate(StratifiedKFold(10, shuffle=True, random_state=42).split(y, y)): g[b] = k
    np.save(p, g)
f10 = np.load(p); assert ((f10 // 2) != fold).sum() < 10, ((f10 // 2) != fold).sum()
def jumps(cols):
    """chi2 with 10 degrees of freedom per member: jump of mean and of slope between the two halves, after removing what the plain mean of the others says"""
    X = np.asarray(A[:, cols], np.float64); c = X.mean(1); out = []
    for j in range(X.shape[1]):
        s = 0.
        for k in range(5):
            r = np.where(fold == k)[0]; h = f10[r] == 2 * k; a, b = X[r, j], c[r]; q = np.polyfit(b, a, 3); e = a - np.polyval(q, b); z = (b - b.mean()) / b.std()
            d = e[h].mean() - e[~h].mean(); s += d * d / (e[h].var() / h.sum() + e[~h].var() / (~h).sum()); u = e * z; d = u[h].mean() - u[~h].mean(); s += d * d / (u[h].var() / h.sum() + u[~h].var() / (~h).sum())
        out.append(s)
    return np.array(out)
if __name__ == "__main__":
    B74 = SETS["+ giraffe trees"]; s = jumps(B74); o = np.argsort(-s); print("expected about 10 for a 5-fold file, 99.9 % below 30")
    for i in o[:26]: print(f"{s[i]:8.0f}  {nk[B74[i]]}")
    print("rest: highest %.0f, median %.0f" % (s[o[26:]].max(), np.median(s[o[26:]]))); json.dump({nk[B74[i]]: float(s[i]) for i in range(len(B74))}, open(R + "st/tenfold.json", "w"))
