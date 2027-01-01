"""Exact leak test. Reference: a smooth logistic regression with ~60 numbers fitted on all rows (it cannot remember single rows).
d_i = member - reference, r_j = y_j - p_reference(j). In a cell (same value / same pair of bins):
  other folds: the member was trained on r_j  -> d_i follows r_j a little  (A, must be larger)
  same fold  : the member never saw r_j       -> only the true common signal (B)
Clean: B < A.  Labels of the own fold inside the features: B >= A."""
from fast import *
import sys
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
O = np.load(R + "st/O.npy", mmap_mode="r"); names = json.load(open(R + "st/names.json"))
f10 = np.empty(n, np.int8)
for k, (_, v) in enumerate(StratifiedKFold(10, shuffle=True, random_state=42).split(np.zeros(n), y)): f10[v] = k
pc = R + "st/smooth.npy"
if not os.path.exists(pc):
    tr = pd.read_csv(R + "data/train.csv"); F = [c for c in tr.columns if c not in ("id", "attrition")]; num = [c for c in F if tr[c].dtype.kind in "if"]
    Z = tr[num].to_numpy(float); Z = (Z - Z.mean(0)) / Z.std(0); D = pd.get_dummies(tr[[c for c in F if c not in num]].astype(str), drop_first=True).to_numpy(float); X = np.hstack([Z, Z ** 2 - 1, D])
    s = LogisticRegression(C=1., max_iter=300).fit(X, y).decision_function(X); np.save(pc, s); print("smooth reference: AUC", round(auc(s), 5), "numbers", X.shape[1])
s0 = np.load(pc); r = y - 1 / (1 + np.exp(-s0)); r = r - r.mean()
G = np.load(R + "st/groups.npz"); keys = G.files; one, two = [c for c in keys if "*" not in c and c not in ("three", "random")], [c for c in keys if "*" in c]
def ab(d, c, fo, NF, h=20):
    k0 = np.unique(G[c][:n], return_inverse=True)[1]; K = k0.max() + 1; k = k0 * NF + fo
    nk = np.bincount(k, minlength=K * NF).reshape(K, NF).astype(float); D = np.bincount(k, d, K * NF).reshape(K, NF); Q = np.bincount(k, r, K * NF).reshape(K, NF); dr = np.bincount(k, d * r, K * NF).reshape(K, NF)
    N = nk.sum(1); q = (N >= 50) & (nk.min(1) >= 2); same, ns = (D * Q - dr).sum(1)[q], (nk * (nk - 1)).sum(1)[q]; oth, no = (D.sum(1) * Q.sum(1) - (D * Q).sum(1))[q], (N ** 2 - (nk ** 2).sum(1))[q]
    # learning from one row scales like 1/cell size: compare N*(A-B)
    return N[q], N[q] * (oth / no - same / ns), N[q] * (dr.sum(1)[q] / N[q])
def test(o, cs, fo, NF):
    num = den = 0
    for c in cs:
        N, e, own = ab(o, c, fo, NF); w = np.ones(len(e)); g = np.arange(len(e)) % 20; J = np.array([e[g != i].mean() for i in range(20)]); se = np.sqrt(19 / 20 * ((J - J.mean()) ** 2).sum()) + 1e-12; num += e.mean() / se ** 2; den += 1 / se ** 2
    return num / den, num / den ** .5
if __name__ == "__main__":
    want = [i for i, x in enumerate(names) if len(sys.argv) < 2 or any(q in x for q in sys.argv[1:])]; rows = []
    for i in want:
        o = np.asarray(O[:, i], float); o = o * (s0.std() / o.std()); o = o - o.mean() - (s0 - s0.mean()); a = dict(member=names[i])
        for tag, fo, NF in (("5", fold, 5), ("10", f10, 10)):
            for t2, cs in (("one", one), ("pairs", two)): v, z = test(o, cs, fo, NF); a[t2 + tag] = v; a[t2 + tag + "_z"] = z
        rows.append(a)
    d = pd.DataFrame(rows); print(d.round(3).to_string(index=False))
