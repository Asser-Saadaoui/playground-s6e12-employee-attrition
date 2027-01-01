"""10-fold test with a clean reference: every member is explained by files that surely have 5 folds, then the two halves of each part are compared."""
from tenfold import *
ref = [ix[k] for k in ("ours:points", "ours:stumps", "ours:trees", "next2060:glmboost_pair", "next2060:realmlp_dec1_mean5", "next2060:gentf_random", "mamarin:gen_tf_d256_e10", "mamarin:xgb_d4_raw_lrstart", "dimitrios:m016_xgb_b4_bin4096_npt5", "dimitrios:m018_r1b_causal", "dimitrios:m031_r1b_gru", "vedant:gpt2")]
B74 = SETS["+ giraffe trees"]; Q = np.asarray(A[:, ref], np.float64); s = np.zeros(len(B74))
for k in range(5):
    r = np.where(fold == k)[0]; h = f10[r] == 2 * k; Z = Q[r]; m0 = Z.mean(1, keepdims=True); base = np.hstack([np.ones((len(r), 1)), Z, m0 ** 2, m0 ** 3])
    for j, i in enumerate(B74):
        P = np.delete(base, 1 + ref.index(i), 1) if i in ref else base; a = np.asarray(A[r, i], np.float64); e = a - P @ np.linalg.lstsq(P[::5], a[::5], rcond=None)[0]; z = (m0[:, 0] - m0.mean()) / m0.std()
        for u in (e, e * z): s[j] += (u[h].mean() - u[~h].mean()) ** 2 / (u[h].var() / h.sum() + u[~h].var() / (~h).sum())
ten = [B74[j] for j in range(len(B74)) if s[j] > 60]; print("10 folds:", {nk[i]: round(float(s[B74.index(i)])) for i in ten}); rest = sorted(s[j] for j in range(len(B74)) if s[j] <= 60); print("others: %d files, highest %s, median %.0f (expected 10)" % (len(rest), np.round(rest[-5:], 0).tolist(), np.median(rest)))
json.dump([nk[i] for i in ten], open(R + "st/tenfold_members.json", "w"))
