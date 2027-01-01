"""The 19 GPT-2 readers of the TPU run on top of files 11 and 12 (base columns + third reader). Rule fixed before: at least +1 and 4 of 5 folds on the base split.
python tpu.py 62|122 bag,small,both,n1,n4,n10 | python tpu.py write62|write122 <name> bag|both"""
import sys; from reader3 import *; from wide import WIDE
q = np.load(R + "seq/out1/gpt2_orders.npz"); full_ = q["done"].all(1); GO, GT = q["oof"][full_], q["test"][full_]
def bag(k=None): return two(GO[:k].mean(0), GT[:k].mean(0))
def small(): s = np.load(R + "seq/out1/small_networks.npz"); return two(s["oof"].mean(0), s["test"].mean(0))
def new(w): return {"bag": lambda: [bag()], "small": lambda: [small()], "both": lambda: [bag(), small()]}[w]() if w[0] != "n" else [bag(int(w[1:]))]
if __name__ == "__main__":
    r3 = two(z["oof"].astype(np.float64), np.stack([z[f"test_{k}"] for k in range(5)]).astype(np.float64).mean(0))
    big = "122" in sys.argv[1]; base, C = (WIDE, .003) if big else (B62, .01)
    if sys.argv[1].startswith("write"): submission(sys.argv[2], [r3] + new(sys.argv[3]), C=C, base=base); sys.exit()
    c = bag(); print(len(GO), "complete readers | mean alone, mean of folds %.6f" % np.mean([auc(c[0], fold == k) for k in range(5)]), "| spread test column %.4f" % c[1].std(), flush=True)
    X0 = np.hstack([np.asarray(A[:, base]), np.asarray(r3[0], np.float32)[:, None]]); P0 = {}
    def run(X, s, tag):
        g = fold if s is None else splits(s); w = None; out = []
        for k in range(5): a = g != k; w = fit_lr(X[a], y[a], C, w); out.append(auc_(X[~a] @ w[:-1], y[~a]))
        return np.array(out), w
    for s in (None, 7, 17): P0[s] = run(X0, s, "")[0]
    print(f"base {X0.shape[1]} columns, CV {P0[None].mean():.6f}", flush=True)
    for t in sys.argv[2].split(","):
        cols = new(t); X = np.hstack([X0] + [np.asarray(c[0], np.float32)[:, None] for c in cols]); line = []
        for s in (None, 7, 17):
            o, w = run(X, s, t); d = (o - P0[s]) * 1e5; line.append(f"{d.mean():+.2f} {int((d > 0).sum())}/5" + (f" {d.round(1).tolist()} CV {o.mean():.6f}" if s is None else ""))
        print(f"+ {t:<6} {' | '.join(line)} | weights {w[X0.shape[1] - 1:-1].round(3).tolist()}", flush=True)
