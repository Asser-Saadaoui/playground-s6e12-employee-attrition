"""Does a member know the labels of the rows it is scored on?
Group rows by a value v. Label luck of the group: L_v = mean(y - p_ref) on train, p_ref = our own trees (clean).
A clean member: (mean score on train OOF - mean score on test) in the group does not depend on L_v. A member that saw the labels: positive slope.
Both means are taken relative to our own trees, so the usual differences between the rows cancel."""
from fast import *
import sys
O, T = np.load(R + "st/O.npy", mmap_mode="r"), np.load(R + "st/T.npy", mmap_mode="r"); names = json.load(open(R + "st/names.json"))
z = np.load(R + "oof/01_baselines.npz"); p = z["oof_points"].astype(float); p = p if p.max() <= 1 and p.min() >= 0 else 1 / (1 + np.exp(-p)); res = y - p * y.mean() / p.mean()
ref = names.index("ours:points"); ro, rt = np.asarray(O[:, ref], float), np.asarray(T[:, ref], float)
p_c = R + "st/groups.npz"
if not os.path.exists(p_c):
    tr, te = pd.read_csv(R + "data/train.csv"), pd.read_csv(R + "data/test.csv"); F = [c for c in te.columns if c != "id"]; a = pd.concat([tr[F], te[F]], ignore_index=True); g = {}
    for c in F: g[c] = np.unique(a[c].astype(str) if a[c].dtype == object else a[c], return_inverse=True)[1]
    q = {c: pd.qcut(a[c], 20, labels=False, duplicates="drop").to_numpy() for c in ("engagement_score", "burnout_score", "manager_support_score", "work_life_balance_score", "overtime_hours_per_week", "salary_hike_pct", "monthly_income")}
    k = list(q)
    for i in range(len(k)):
        for j in range(i): g[k[i][:8] + "*" + k[j][:8]] = q[k[i]] * 50 + q[k[j]]
    g["three"] = q["engagement_score"] * 2500 + q["burnout_score"] * 50 + q["manager_support_score"]; g["random"] = np.random.default_rng(0).integers(0, 5000, len(a))
    np.savez(p_c, **{c: v.astype(np.int32) for c, v in g.items()})
G = np.load(p_c); keys = G.files; one, two = [c for c in keys if "*" not in c and c not in ("three", "random")], [c for c in keys if "*" in c]
def cells(c):
    k = np.unique(G[c], return_inverse=True)[1]; K = k.max() + 1; a, b = k[:n], k[n:]; ca, cb = np.bincount(a, minlength=K), np.bincount(b, minlength=K); ok = (ca >= 40) & (cb >= 20)
    return a, b, K, ca, cb, ok, np.bincount(a, res, K)
CELL = {c: cells(c) for c in keys}
def slope(o, t, cs):
    num = den = var = 0
    for c in cs:
        a, b, K, ca, cb, ok, L = CELL[c]; d = np.bincount(a, o, K)[ok] / ca[ok] - np.bincount(b, t, K)[ok] / cb[ok]; l = L[ok] / ca[ok]; w = 1 / (1 / ca[ok] + 1 / cb[ok]); d = d - (w * d).sum() / w.sum(); l = l - (w * l).sum() / w.sum()
        s = (w * d * l).sum(); num += s; den += (w * l * l).sum(); var += (w * w * d * d * l * l).sum()
    return num / den, num / var ** .5
if __name__ == "__main__":
    want = [i for i, x in enumerate(names) if len(sys.argv) < 2 or any(s in x for s in sys.argv[1:])]; rows = []
    for i in want:
        o, t = np.asarray(O[:, i], float) - ro, np.asarray(T[:, i], float) - rt
        r = dict(member=names[i])
        for tag, cs in (("values", one), ("pairs", two), ("three", ["three"]), ("random", ["random"])): r[tag], r[tag + "_z"] = slope(o, t, cs)
        rows.append(r)
    d = pd.DataFrame(rows).sort_values("pairs_z", ascending=False); print(d.round(3).to_string(index=False))
