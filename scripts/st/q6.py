from fast import *
from leak4 import f10
D = R + "bank/sametsssx_s6e12-oof-bank-glmboost-token-te/"; L = np.load(D + "fo10_tokllr_oof.npy").astype(np.float64); LT = np.load(D + "fo10_tokllr_test.npy").astype(np.float64); F = {k: np.load(D + f"fo10_{k}_oof.npy").astype(np.float64) for k in ("mean", "csv", "rev", "perm", "driver")}; FT = {k: np.load(D + f"fo10_{k}_test.npy").astype(np.float64) for k in F}; S, ST = L.sum(1), LT.sum(1); lr, lrt = np.load(D + "fieldllr_lr_oof.npy").astype(float), np.load(D + "fieldllr_lr_test.npy").astype(float)
print("total minus sum of tokens: train sd %.5f mean %.5f | test sd %.5f mean %.5f | total itself sd %.3f" % ((F["mean"] - S).std(), (F["mean"] - S).mean(), (FT["mean"] - ST).std(), (FT["mean"] - ST).mean(), F["mean"].std())); print("mean of the 4 orders minus total: train %.2e test %.2e" % ((sum(F[k] for k in ("csv", "rev", "perm", "driver")) / 4 - F["mean"]).std(), (sum(FT[k] for k in ("csv", "rev", "perm", "driver")) / 4 - FT["mean"]).std()))
print("AUC: total %.6f, sum of tokens %.6f, fieldllr_lr %.6f" % (auc(F["mean"]), auc(S), auc(lr)))
# the author's second-level model: weights per part, recovered by regression inside each part
X = np.column_stack([L, F["csv"], F["rev"], F["perm"], F["driver"], np.ones(n)]); W = []; res = []
for k in range(10): q = f10 == k; w, *_ = np.linalg.lstsq(X[q], lr[q], rcond=None); W.append(w); res.append((lr[q] - X[q] @ w).std())
W = np.array(W); print("fieldllr_lr is a linear function of its inputs inside each part: remainder sd", np.round(res, 6)[:4], "| spread of the weights over parts (first tokens)", W[:, :4].std(0).round(4), "means", W[:, :4].mean(0).round(4))
Xt = np.column_stack([LT, FT["csv"], FT["rev"], FT["perm"], FT["driver"], np.ones(m)]); print("test file against mean weights: sd of the difference %.6f" % (lrt - Xt @ W.mean(0)).std())
dev = np.einsum("ij,ij->i", X, W[f10] - W.mean(0)); print("part of fieldllr_lr that differs between the parts: sd %.5f" % dev.std(), "| its correlation with the label, inside the parts:", np.array([np.corrcoef(dev[f10 == k], y[f10 == k])[0, 1] for k in range(10)]).round(4))
