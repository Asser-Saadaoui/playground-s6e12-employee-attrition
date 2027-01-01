"""One of our own models alone as a file. python sub_alone.py name networks.npz"""
import sys
from nets import *
name, f = sys.argv[1:3]; z = np.load(f); o, t = z["oof"].mean(0), z["test"].astype(np.float64).mean(0); t = t + np.log(y.mean() / (1 - y.mean())); line(name, o)
s = pd.DataFrame({"id": TID, "attrition": 1 / (1 + np.exp(-t))}); assert len(s) == 299867 and s.attrition.between(0, 1).all() and s.id.is_unique and s.attrition.nunique() > 290000 and list(s.id) == list(pd.read_csv(R + "subs/06_clean74.csv", usecols=["id"]).id)
s.to_csv(R + f"subs/{name}.csv", index=False); r = pd.read_csv(R + "subs/06_clean74.csv").attrition
print("mean prediction %.4f (06: %.4f) | rank correlation with 06: %.5f" % (s.attrition.mean(), r.mean(), s.attrition.corr(r, method="spearman")))
