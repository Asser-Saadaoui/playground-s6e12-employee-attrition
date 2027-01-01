"""Trees with the surprise columns on the clean 62, and next to them the older version from the small label-free network. python gate_sur.py new|old|both"""
import sys; from gate import *
load = lambda f: (lambda z: two(z["oof"], z["test"]))(np.load(R + f"st/{f}.npz")); w = sys.argv[1]
if w == "new": gate("+ surprise trees (large network)", [load("trees_surA")])
if w == "old": gate("+ surprise trees (small network)", [load("trees_nllA")])
if w == "both":
    s = load("trees_surA"); o = np.load(R + "st/trees_surA.npz")["oof"]; own = np.asarray(A[:, ix["ours:trees"]]); print("alone %.6f" % np.mean([auc(o, fold == k) for k in range(5)]), "| correlation with our plain trees %.4f, with the older surprise trees %.4f" % (np.corrcoef(s[0], own)[0, 1], np.corrcoef(s[0], load("trees_nllA")[0])[0, 1]), flush=True)
    q = np.load(R + "seq/out_t4/small_networks.npz"); s4 = two(q["oof"].mean(0), q["test"].mean(0)); z = np.load(R + "seq/out_enc/encoder.npz"); en = two(z["oof"].mean(0), z["test"].mean(0)); gate("+ surprise trees + our two networks", [s, s4, en])
