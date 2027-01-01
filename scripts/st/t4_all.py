"""All networks of part 1 (8 on folds 0-2, 4 on folds 3-4) and the evidence per token in the stack of 74. python t4_all.py all|tokens|both"""
import sys
from nets import *
D = R + "seq/out_t4/"; P1, BT = D + "small_networks.npz", D + "small_networks_by_token.npz"; what = sys.argv[1]
z = np.load(P1); four = two(z["oof"].mean(0), z["test"].mean(0)); o, t, C = small_all([P1], BT); al = two(o, t)
if what == "all":
    line("4 networks", z["oof"].mean(0)); line(f"networks per fold {C.tolist()}", o); compare({"4 networks": four, "8, 8, 8, 4, 4 networks": al})
else:
    b = np.load(BT); X, Y = b["oof"].astype(np.float32), b["test"].astype(np.float32); keep = [j for j in range(X.shape[1]) if X[:, j].std() > 1e-6]; tok = [two(X[:, j], Y[:, j]) for j in keep]; print(len(keep), "token columns", flush=True)
    compare({"39 token columns": tok} if what == "tokens" else {"all networks + 39 token columns": [al] + tok})
