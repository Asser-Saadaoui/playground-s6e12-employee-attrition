"""Gate for a new column on the clean 62 files: gain on the base folds and on two other splits, folds up, t. python gate.py own|story"""
import sys; from wide import *
from nets import *
def gate(tag, cols, base=B62, C=.01, seeds=(None, 7, 17)):
    X0 = np.asarray(A[:, base]); X = np.hstack([X0] + [np.asarray(c[0], np.float32)[:, None] for c in cols]); line = []; D = []
    for s in seeds:
        g = fold if s is None else splits(s); w0 = w1 = None; d = []
        for k in range(5): a = g != k; w0 = fit_lr(X0[a], y[a], C, w0); w1 = fit_lr(X[a], y[a], C, w1); d.append((auc(X[~a] @ w1[:-1], None) if False else auc_(X[~a] @ w1[:-1], y[~a]) - auc_(X0[~a] @ w0[:-1], y[~a])) * 1e5)
        d = np.array(d); D.append(d); line.append(f"{d.mean():+.2f} {int((d > 0).sum())}/5")
    d = D[0]; print(f"{tag:<34} base folds {line[0]} t {d.mean() / (d.std(ddof=1) / 5 ** .5):+.1f} {d.round(1).tolist()} | other splits {' , '.join(line[1:])} | weights {w1[len(base):-1].round(3).tolist()} [{time.time() - T0:.0f} s]", flush=True)
def auc_(s, t): o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1); q = t > 0; p = q.sum(); return (r[q].sum() - p * (p + 1) / 2) / (p * (len(s) - p))
T0 = time.time()
if __name__ == "__main__":
    if sys.argv[1] == "own":
        q = np.load(R + "seq/out_t4/small_networks.npz"); s4 = two(q["oof"].mean(0), q["test"].mean(0)); z = np.load(R + "seq/out_enc/encoder.npz"); en = two(z["oof"].mean(0), z["test"].mean(0))
        gate("our 4 small networks", [s4]); gate("our fill-in transformer", [en]); gate("both", [s4, en]); gate("control: small networks, rows shuffled", [(s4[0][np.random.default_rng(0).permutation(n)], None)])
    else:
        import pub3; s = pub3.new["storyteller from zero"]; print("alone", round(np.mean([auc(s[0], fold == j) for j in range(5)]), 6), "test/train spread", round(float(s[1].std() / s[0].std()), 3)); gate("storyteller from zero", [s])
