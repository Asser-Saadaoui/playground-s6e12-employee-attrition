"""Fold 0 only: do the networks that also read unlabelled rows bring something the stack of 74 does not have?"""
from nets import *
z = np.load(R + "seq/out_t4/recipes_fold0.npz"); rows = z["rows"]; assert (rows == np.where(fold == 0)[0]).all()
def col(a): o = np.full(n, np.nan); o[rows] = a; return two(o)
new = {f"{k}: mean of 4": col(z[k].mean(0)) for k in ("base", "unknown", "semi")}; new["all 12, one mean"] = col(np.mean([z[k].mean(0) for k in ("base", "unknown", "semi")], 0)); new["three means, one column each"] = [new[f"{k}: mean of 4"] for k in ("base", "unknown", "semi")]
compare(new, inside=0)
