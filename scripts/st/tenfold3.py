"""Third version: only our own three files (5 folds for sure) as the reference. A second pass adds the files that passed."""
from tenfold import *
B74 = SETS["+ giraffe trees"]; own = [ix[k] for k in ("ours:points", "ours:stumps", "ours:trees")]
def test(ref):
    Q = np.asarray(A[:, ref], np.float64); s = np.zeros(len(B74))
    for k in range(5):
        r = np.where(fold == k)[0]; h = f10[r] == 2 * k; Z = Q[r]; m0 = Z.mean(1, keepdims=True); z = (m0[:, 0] - m0.mean()) / m0.std()
        for j, i in enumerate(B74):
            U = np.delete(Z, ref.index(i), 1) if i in ref else Z; P = np.hstack([np.ones((len(r), 1)), U, U ** 2, m0 ** 3]); a = np.asarray(A[r, i], np.float64); e = a - P @ np.linalg.lstsq(P[::5], a[::5], rcond=None)[0]
            for u in (e, e * z): s[j] += (u[h].mean() - u[~h].mean()) ** 2 / (u[h].var() / h.sum() + u[~h].var() / (~h).sum())
    return s
s1 = test(own); good = [B74[j] for j in np.argsort(s1) if s1[j] < 23][:14]; good = own + [i for i in good if i not in own]; s2 = test(good)
o = np.argsort(-s2); print("pass 2, reference:", [nk[i].split(":")[1] for i in good]); print("member, pass 1 (own files only), pass 2 (expected about 10)")
for j in o[:24]: print(f"{s1[j]:7.0f}{s2[j]:8.0f}  {nk[B74[j]]}")
print("rest: highest pass 1 %.0f, pass 2 %.0f, medians %.0f and %.0f" % (s1[o[24:]].max(), s2[o[24:]].max(), np.median(s1[o[24:]]), np.median(s2[o[24:]])))
