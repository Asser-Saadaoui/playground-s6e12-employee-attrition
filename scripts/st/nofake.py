"""CV of the stack with and without the 10-fold files, and the noise of a comparison on the public (60k rows) and private (240k rows) part."""
from clean import *
import sys; t0 = time.time(); ten = set(json.load(open(R + "st/tenfold_members.json"))); b74 = SETS["+ giraffe trees"]; C = .02; W = {}
sets = {"46 (file 03)": b46, "74 (file 06)": b74, "74 without the 10-fold files": [i for i in b74 if nk[i] not in ten]}
def run(cols):
    X = np.asarray(A[:, cols]); o = np.zeros(n); w = None; f = []
    for k in range(5): a = fold != k; w = fit_lr(X[a], y[a], C, w); z = X[~a] @ w[:-1]; o[~a] = (z - z.mean()) / z.std(); f.append(auc(o, ~a))
    return o, np.array(f)
O = {}; f0 = None
for tag, cols in sets.items():
    O[tag], f = run(cols); f0 = f if f0 is None else f0; print(f"{tag:<32}{len(cols):>4} members | CV {f.mean():.6f} | against file 03 {((f - f0) * 1e5).mean():+.1f} {((f - f0) * 1e5).round(0).astype(int).tolist()} [{time.time() - t0:.0f} s]", flush=True)
g = np.random.default_rng(1); a, b, c = O.values(); D = {60000: [], 240000: []}
for size in D:
    for _ in range(60): q = g.choice(n, size, replace=False); D[size].append([auc(b, q) - auc(a, q), auc(c, q) - auc(a, q)])
    d = np.array(D[size]) * 1e5; print(f"{size} rows: 06 minus 03 = {d[:, 0].mean():+.1f} ± {d[:, 0].std() / np.sqrt(1 - size / n):.1f} | without 10-fold files minus 03 = {d[:, 1].mean():+.1f} ± {d[:, 1].std() / np.sqrt(1 - size / n):.1f}  (unit 0.00001 AUC, one draw) [{time.time() - t0:.0f} s]", flush=True)
