"""Test columns aligned with the train columns: same smooth part (regression on fixed functions of the inputs), own remainder. Writes AX.npy (train), BX.npy (test), ax.json"""
from match import *
t0 = time.time(); S7 = ("ours", "mamarin", "dimitrios", "vedant", "next2060", "yekenot", "giraffe", "samet", "jinusun", "goodpjw2008"); A, B, nk, sk = load(S7, tokens=True, drop=("next2060:realmlp", "next2060:glmboost")); Q, Qt = phi()
G, Gt = (Q.T.astype(np.float64) @ Q) / n, (Qt.T.astype(np.float64) @ Qt) / m; r = 1e-6 * np.eye(len(G)); c, ct = np.linalg.solve(G + r, (Q.T.astype(np.float64) @ A) / n), np.linalg.solve(Gt + r, (Qt.T.astype(np.float64) @ B) / m)
B = B - Qt @ (ct - c).astype(np.float32); np.save(R + "st/AX.npy", A); np.save(R + "st/BX.npy", B); json.dump([nk, [str(x) for x in sk]], open(R + "st/ax.json", "w")); print(A.shape, B.shape, "%.0f s" % (time.time() - t0))
