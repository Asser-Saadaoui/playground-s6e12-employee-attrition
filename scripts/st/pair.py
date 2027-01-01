"""Which second final file helps most next to 09? For every candidate: nested CV, the spread of the AUC difference on 240,000 private rows (DeLong), and the expected private gain from having two files.
python pair.py oof <name> | python pair.py table"""
import sys; from wide import *
from scipy.stats import norm, rankdata
own5 = None
def sets(name):
    if name == "09 (62 clean files)": return B62, []
    if name == "03 (46 files)": return SETS["b46"] if "b46" in SETS else b46, []
    if name == "06 (74 files, 12 with 10 folds)": return SETS["+ giraffe trees"], []
    if name == "wide (122 clean files)": return WIDE, []
    if name == "09 without GPT-2": return [i for i in B62 if not nk[i].startswith("vedant")], []
    from nets import small_all, two, src
    q = np.load(R + "seq/out_t4/small_networks.npz"); s4 = two(q["oof"].mean(0), q["test"].mean(0)); z = np.load(R + "seq/out_enc/encoder.npz"); en = two(z["oof"].mean(0), z["test"].mean(0))
    return src("ours"), [s4, en]
NAMES = ["09 (62 clean files)", "03 (46 files)", "06 (74 files, 12 with 10 folds)", "wide (122 clean files)", "09 without GPT-2", "08 (our own models)"]
if sys.argv[1] == "oof":
    j = int(sys.argv[2]); base, extra = sets(NAMES[j]); X = np.asarray(A[:, base]); X = np.hstack([X] + [np.asarray(c[0], np.float32)[:, None] for c in extra]) if extra else X
    o = np.zeros(n); w = None
    for k in range(5): a = fold != k; w = fit_lr(X[a], y[a], .01, w); o[~a] = X[~a] @ w[:-1] + w[-1]
    np.save(R + f"st/pair_{j}.npy", o); print(NAMES[j], X.shape[1], "columns, mean of folds %.6f" % np.mean([auc(o, fold == k) for k in range(5)]), flush=True)
else:
    pos = y > 0; m1, m0 = pos.sum(), (~pos).sum(); O = [np.load(R + f"st/pair_{j}.npy") for j in range(len(NAMES))]
    def place(s):
        r = rankdata(s); return (r[pos] - rankdata(s[pos])) / m0, 1 - (r[~pos] - rankdata(s[~pos])) / m1
    V = [place(s) for s in O]; N = 240_000; p = pos.mean(); f = lambda s: np.array([auc(s, fold == k) for k in range(5)]); F = [f(s) for s in O]
    print(f"{'second file':<34} {'CV':>9} {'gap to 09':>10} {'folds better':>13} {'spread of the gap on private':>29} {'expected gain of the pair':>26}   (unit 0.00001 AUC)")
    for j in range(1, len(NAMES)):
        d1, d0 = V[j][0] - V[0][0], V[j][1] - V[0][1]; sd = (d1.var() / (N * p) + d0.var() / (N * (1 - p))) ** .5 * 1e5; g = (F[j] - F[0]) * 1e5; mu = g.mean()
        e = lambda mu: sd * (norm.pdf(mu / sd) + mu / sd * norm.cdf(mu / sd)) - max(mu, 0)
        print(f"{NAMES[j]:<34} {F[j].mean():9.6f} {mu:+10.1f} {int((g > 0).sum()):>10}/5 {sd:29.1f} {e(mu):26.2f}" + (f"   (if its real gap is 0: {e(0):.2f}, if -2: {e(-2):.2f})" if j == 2 else ""))
