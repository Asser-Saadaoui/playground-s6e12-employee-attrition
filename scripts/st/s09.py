"""Candidate finals without any 10-fold file: how much do they differ from 03 and 06 on the test rows?"""
from wide import *
from scipy.stats import spearmanr
def fit(cols, C): X = np.asarray(A[:, cols]); w = fit_lr(X, y, C); return np.asarray(B[:, cols]) @ w[:-1] + w[-1]
T = {"clean62 C=.01": fit(B62, .01), "wide122 C=.003": fit(WIDE, .003)}
for f in ("03_stack46", "06_clean74", "08_own_only"): p = pd.read_csv(R + f"subs/{f}.csv").attrition.to_numpy(); T[f] = np.log(p / (1 - p))
k = list(T); print(pd.DataFrame([[round(float(spearmanr(T[a], T[b])[0]), 6) for b in k] for a in k], index=k, columns=k).to_string())
w = fit_lr(np.asarray(A[:, SETS["+ giraffe trees"]]), y, .02); g = [i for i, c in enumerate(SETS["+ giraffe trees"]) if nk[c] in T10]; Z = np.asarray(A[:, SETS["+ giraffe trees"]]) @ w[:-1]; G = np.asarray(A[:, SETS["+ giraffe trees"]])[:, g] @ w[:-1][g]; print("share of the 06 stack carried by the 12 ten-fold files: %.2f" % (np.cov(G, Z)[0, 1] / Z.var()))
