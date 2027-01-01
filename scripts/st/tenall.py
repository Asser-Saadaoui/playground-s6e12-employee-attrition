"""Which of ALL public files were trained on 10 folds? Raw files, clean 5-fold reference. Inside one of our 5 folds, a 10-fold file comes from two different models, so its remainder jumps between the two halves. Writes tenfold_all.json"""
from clean import *
from tenfold import f10
O = np.load(R + "st/O.npy", mmap_mode="r"); nm = json.load(open(R + "st/names.json")); ref = ["ours:trees", "dimitrios:m016_xgb_b4_bin4096_npt5", "mamarin:gen_tf_d256_e10"]
half = f10 % 2 == 0; Rf = np.asarray(O[:, [nm.index(k) for k in ref]], np.float64); s = {}; q = {}
rnd = np.random.default_rng(0).random(n) < .5
for c in nm:
    v = np.asarray(O[:, nm.index(c)], np.float64); U = Rf[:, [j for j in range(3) if ref[j] != c]]; t = [0, 0]
    for k in range(5):
        r = np.where(fold == k)[0]; x = U[r]; P = np.hstack([np.ones((len(r), 1)), x, x ** 2, x[:, :1] ** 3]); e = v[r] - P @ np.linalg.lstsq(P[::3], v[r][::3], rcond=None)[0]; z = (x[:, 0] - x[:, 0].mean()) / x[:, 0].std()
        for i, h in enumerate((half[r], rnd[r])):
            for u in (e, e * z): t[i] += (u[h].mean() - u[~h].mean()) ** 2 / (u[h].var() / h.sum() + u[~h].var() / (~h).sum())
    s[c] = t
if __name__ == "__main__":
    json.dump({k: [round(float(a), 1) for a in v] for k, v in s.items()}, open(R + "st/tenfold_all.json", "w"))
    print("file: halves of the 10 folds, random halves (about 10 expected for both), AUC")
    for c in sorted(nm, key=lambda c: -s[c][0]): print(f"{s[c][0]:8.0f}{s[c][1]:5.0f}  {np.mean([auc(np.asarray(O[:, nm.index(c)]), fold == k) for k in (0,)]):.5f}  {c}" + ("" if c in nk else "   (not in the prepared table)"))
