from fast import *
z = np.load(R + "st/e3.npz"); a, b, c = (z[k].astype(float) for k in ("base", "k34", "k52")); rng = np.random.default_rng(0); D = []
pub, prv = int(.2 * m), m - int(.2 * m)
for r in range(60):
    q = rng.permutation(n); i, j = q[:pub], q[pub:pub + prv]; D.append([auc(b, i) - auc(a, i), auc(b, j) - auc(a, j), auc(c, i) - auc(a, i)])
D = np.array(D) * 1e5; print("k34 against base, x1e-5 | public-size sample: mean %.1f sd %.1f | private-size: mean %.1f sd %.1f | k52 public-size: mean %.1f sd %.1f" % (D[:, 0].mean(), D[:, 0].std(), D[:, 1].mean(), D[:, 1].std(), D[:, 2].mean(), D[:, 2].std()))
