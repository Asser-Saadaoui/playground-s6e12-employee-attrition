"""How far are other finished files from file 13 on the test rows? Label-free gain of a 50:50 mean of two equally good files = E[p(1-p) d^2] / 8 (unit 1e-5 nats, about the same as 0.00001 AUC)."""
from gate13 import *; import pandas as pd, glob
from scipy.stats import spearmanr
S = R + "subs/"; TE = pd.read_csv(S + "13_clean62_readers.csv"); ID = TE.id.to_numpy(); s13 = lo(TE.attrition.to_numpy()); p = 1 / (1 + np.exp(-s13)); order = np.argsort(s13)
def match(v):
    """same order as v, values of file 13 (only the ranking counts for AUC)"""
    o = np.empty(len(v)); o[np.argsort(v, kind="stable")] = s13[order]; return o
def show(tag, v): m = match(np.asarray(v, np.float64)); d = m - s13; q = p * (1 - p); print(f"{tag:<44} rank corr {np.corrcoef(np.argsort(np.argsort(m)), np.argsort(np.argsort(s13)))[0, 1]:.6f} | rms difference {np.sqrt((d ** 2).mean()):.4f} | gain of the mean if equally good {(q * d ** 2).mean() / 8 * 1e5:+.2f}", flush=True)
if __name__ == "__main__":
    for f in sorted(glob.glob(S + "*.csv")):
        if "/13_" not in f: d = pd.read_csv(f); assert (d.id.to_numpy() == ID).all(); show("ours " + os.path.basename(f)[:-4], d.attrition.to_numpy())
    G = R + "bank_new/lucifer19_golden-signal-s6e12-members/"
    for v in ("v5_fixed_order", "v6"): d = pd.read_csv(G + f"submission_{v}.csv"); show("lucifer19 " + v, d.set_index("id").loc[ID].iloc[:, 0].to_numpy())
    for v in ("v7", "v8", "v9"):
        z = np.load(G + f"submission_{v}.npz", allow_pickle=False); k = [k for k in z.files if z[k].shape == (299867,) and z[k].dtype.kind == "f"]; print(v, {a: (z[a].shape, str(z[a].dtype)) for a in z.files}); [show(f"lucifer19 {v} {a}", z[a]) for a in k]
    for f in sorted(glob.glob(R + "bank/fitted/*/submission.csv")): d = pd.read_csv(f).set_index("id").loc[ID].iloc[:, 0].to_numpy(); show("public-fitted " + f.split("/")[-2], d)
