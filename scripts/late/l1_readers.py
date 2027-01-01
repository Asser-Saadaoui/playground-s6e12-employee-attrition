"""After the deadline: the second TPU run brought 32 more GPT-2 readers (column orders 50 to 81). One mean of all 51 readers instead of 19, everything else as in files 13 and 17.
Rule fixed before the run: at least +1 (0.00001 AUC) and better in 4 of 5 folds on our split, against file 13. Writes the tables X13r, Y13r (67 columns) and X14r, Y14r (127 columns)."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../last_day"))
from gate13 import *; t0 = time.time()
def load(d): z = np.load(R + f"seq/{d}/gpt2_orders.npz"); q = z["done"].all(1); return z["oof"][q], z["test"][q]
(O1, T1), (O2, T2) = load("out1"), load("out3"); cv = lambda v: fauc(v).mean(); one = [np.array([cv(v) for v in O]) for O in (O1, O2)]
for nm, O, T, a in (("first run", O1, T1, one[0]), ("second run", O2, T2, one[1])): print(f"{nm}: {len(O)} complete readers, alone {a.min():.5f} to {a.max():.5f}, mean of them {cv(O.mean(0)):.6f} | all finite {bool(np.isfinite(O).all() and np.isfinite(T).all())} | train {O.shape}, test {T.shape}")
O, T = np.concatenate([O1, O2]), np.concatenate([T1, T2]); print("mean of k readers, first run first:", {k: round(cv(O[:k].mean(0)), 6) for k in (1, 4, 10, 19, 30, 40, 51)}, "| second run first:", {k: round(cv(O[::-1][:k].mean(0)), 6) for k in (1, 4, 10, 19, 32)}, f"[{time.time() - t0:.0f} s]", flush=True)
r = np.random.default_rng(0).choice(n, 100000, False); c = np.corrcoef(O[:, r]); i = np.triu_indices(len(O), 1); s = np.array([0] * len(O1) + [1] * len(O2)); print("correlation between two readers: first run %.4f, second run %.4f, one of each %.4f" % tuple(c[i][m].mean() for m in ((s[i[0]] + s[i[1]]) == 0, (s[i[0]] + s[i[1]]) == 2, (s[i[0]] + s[i[1]]) == 1)))
old, new = std(O1.mean(0), T1.mean(0)), std(O.mean(0), T.mean(0))
for w in ("13", "14"):
    X, Y, nm = np.load(D + f"X{w}n.npy"), np.load(D + f"Y{w}n.npy"), json.load(open(D + f"X{w}n.json")); j = nm.index("gpt2_bag19"); print(f"table {w}: {X.shape[1]} columns | the saved column is the mean of the 19: train {np.abs(X[:, j] - old[0]).max():.1e}, test {np.abs(Y[:, j] - old[1]).max():.1e}")
    X[:, j], Y[:, j] = new; nm[j] = "gpt2_bag51"; np.save(D + f"X{w}r.npy", X); np.save(D + f"Y{w}r.npy", Y); json.dump(nm, open(D + f"X{w}r.json", "w"))
# the rule: file 13 (65 columns, one penalty) with the new mean in place of the old one
j = nmX.index("gpt2_bag19"); B0 = np.asarray(X0); X1 = B0.copy(); X1[:, j] = new[0]; line = []
for sp in (None, 7, 17): a, b = run(B0, sp, .01)[0], run(X1, sp, .01)[0]; d = (b - a) * 1e5; line.append(f"{d.mean():+.2f} {int((d > 0).sum())}/5" + (f" {d.round(1).tolist()} CV {a.mean():.6f} -> {b.mean():.6f}" if sp is None else ""))
print("file 13 with 51 readers instead of 19:", " | ".join(line), f"[{time.time() - t0:.0f} s]")
