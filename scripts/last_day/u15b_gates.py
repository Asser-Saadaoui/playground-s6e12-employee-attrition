"""Gain of each new file on top of our 67 columns (65 + the two new networks), one penalty, three splits"""
import sys; from gate13 import *; from u15_files import files; t0 = time.time(); F = files(R); cols = []
for nm, (a, b) in F.items():
    o, v = np.load(a, allow_pickle=False).ravel().astype(np.float64), np.load(b, allow_pickle=False).ravel().astype(np.float64); assert len(o) == n and len(v) == 299867 and np.isfinite(o).all() and np.isfinite(v).all(), nm
    if min(o.min(), v.min()) >= 0 and max(o.max(), v.max()) <= 1: o, v = lo(o), lo(v)
    cols.append(std(o, v))
O, T = np.stack([c[0] for c in cols], 1).astype(np.float32), np.stack([c[1] for c in cols], 1).astype(np.float32); np.savez(D + "new_banks.npz", names=np.array(list(F)), oof=O, test=T); Xb = np.load(D + "X13n.npy"); nb = json.load(open(D + "X13n.json")); np.save(D + "X13q.npy", np.hstack([Xb, O])); json.dump(nb + list(F), open(D + "X13q.json", "w"))
sys.argv = ["x", "13q"]; exec(open(D + "t5_shrink.py").read().split("def famof")[0]); base = np.arange(67); C = .01
def run_(cs):
    out = np.zeros((3, 5)); cs = np.asarray(cs)
    for sp in range(3):
        for k in range(5): m = part[sp] == k; hh, cc = (HT - H[m].sum(0))[np.ix_(cs, cs)], (cT - c[m].sum(0))[cs]; w = np.linalg.solve(hh + np.eye(len(cs)) / C, cc); r = SP[sp] == k; out[sp, k] = auc_(X[r][:, cs] @ w.astype(np.float32), y[r])
    return out
b0 = run_(base); print("67 columns: CV %.6f [%.0f s]" % (b0[0].mean(), time.time() - t0), flush=True); sh = lambda o: " | ".join(f"{((o - b0)[s] * 1e5).mean():+5.2f} {int(((o - b0)[s] > 0).sum())}/5" for s in range(3))
for i, nm in enumerate(F): print(f"+ {nm:<38} {sh(run_([*base, 67 + i]))}", flush=True)
for who in ("areebbb", "k32", "monya1", "abulrob"): idx = [67 + i for i, k in enumerate(F) if k.startswith(who)]; print(f"+ all {len(idx):>2} of {who:<30} {sh(run_([*base, *idx]))}", flush=True)
print("%.0f s" % (time.time() - t0))
