"""Same fold against other folds. For rows i, j in one cell (same value, or same bins of several columns):
   A = mean of d_i * r_j over pairs in DIFFERENT folds, B = the same over pairs in the SAME fold.  d = member minus our trees, r = y - p_ref.
A clean member can only have learned from r_j when j is in another fold, so B <= A. If it saw labels of its own fold, B > A."""
from leakp import *
def excess(o, cs, h=20):
    d = (o - o.mean()); out = []
    for c in cs:
        a, b, K, ca, cb, ok, L = CELL[c]; k = a * 5 + fold; nk = np.bincount(k, minlength=K * 5).reshape(K, 5).astype(float); D = np.bincount(k, d, K * 5).reshape(K, 5); Rr = np.bincount(k, res, K * 5).reshape(K, 5); dr = np.bincount(k, d * res, K * 5).reshape(K, 5)
        N, DD, RR = nk.sum(1), D.sum(1), Rr.sum(1); q = (nk.min(1) >= 2)
        same, ns = ((D * Rr - dr)).sum(1), (nk * (nk - 1)).sum(1); oth, no = DD * RR - (D * Rr).sum(1), N ** 2 - (nk ** 2).sum(1)
        # per cell: difference of the two means, weighted by the number of same-fold pairs / cell size (so that large cells do not rule everything)
        w = ns[q] / N[q]; e = same[q] / ns[q] - oth[q] / no[q]; g = np.arange(q.sum()) % h; J = np.array([(w[g != i] * e[g != i]).sum() / w[g != i].sum() for i in range(h)]); m_ = (w * e).sum() / w.sum(); se = np.sqrt((h - 1) / h * ((J - J.mean()) ** 2).sum()); out.append((m_, se, (w * (oth[q] / no[q])).sum() / w.sum()))
    out = np.array(out); W = 1 / out[:, 1] ** 2; return (W * out[:, 0]).sum() / W.sum(), (W * out[:, 0]).sum() / W.sum() ** .5
if __name__ == "__main__":
    rows = []; want = [i for i, x in enumerate(names) if len(sys.argv) < 2 or any(s in x for s in sys.argv[1:])]
    for i in want:
        o = np.asarray(O[:, i], float) - ro; r = dict(member=names[i])
        for tag, cs in (("values", one), ("pairs", two), ("three", ["three"])): v, z_ = excess(o, cs); r[tag + "_1e6"], r[tag + "_z"] = v * 1e6, z_
        rows.append(r)
    d = pd.DataFrame(rows).sort_values("pairs_z", ascending=False); print(d.round(2).to_string(index=False))
