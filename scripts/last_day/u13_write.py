"""File 17 = our stack with the two public GAM-offset networks. File 18 = 30 % file 17 + 70 % the two public stacks of anshumansingh001 (Solus, CC0; half 16u, half 22u), mixed as log-odds after matching the spread of values."""
from gate13 import *; import pandas as pd; N = R + "bank_new/anshuman375/"; A1 = "Arm1_Anchor_Plus_361v3_BlendMT_"; ld = lambda f: np.load(N + f, allow_pickle=False).ravel().astype(np.float64)
z = [np.load(D + f"f17_{w}.npz") for w in ("13", "14")]; o17, t17 = [np.mean([a[k] for a in z], 0) for k in ("oof", "test")]; f15 = np.load(D + "f15.npz")
def rank_to(v, ref): o = np.empty(len(v)); o[np.argsort(v, kind="stable")] = np.sort(ref); return o
def by_fold(v, ref):
    o = np.empty(n)
    for k in range(5): r = fold == k; o[r] = rank_to(v[r], ref[r])
    return o
S = [("375v2_Track_16u_" + A1), ("t22/375v2_Track_22u_" + A1)]; so = np.mean([by_fold(ld(s + "oof.npy"), o17) for s in S], 0); st = np.mean([rank_to(ld(s + "test.npy"), t17) for s in S], 0); o18, t18 = .3 * o17 + .7 * so, .3 * t17 + .7 * st
b = fauc(f15["oof"]); print("file 15 %.6f" % b.mean())
for nm, o in (("file 17", o17), ("file 18", o18)): d = (fauc(o) - b) * 1e5; print(f"{nm} CV {fauc(o).mean():.6f}, gain over file 15 {d.mean():+.2f} ({(d > 0).sum()}/5: {d.round(1).tolist()})")
TE = pd.read_csv(R + "subs/13_clean62_readers.csv").id; smp = pd.read_csv([os.path.join(r, x) for r, _, fs in os.walk(R + "data") for x in fs if x == "sample_submission.csv"][0]); assert (TE.to_numpy() == smp.id.to_numpy()).all()
for nm, t in (("17_two_gam_networks", t17), ("18_mix_with_public_solus", t18)):
    f = R + f"subs/{nm}.csv"; assert not os.path.exists(f); s = pd.DataFrame({"id": TE, "attrition": 1 / (1 + np.exp(-t))}); assert list(s.columns) == list(smp.columns) and len(s) == 299867 and s.attrition.between(0, 1).all() and not s.isna().any().any(); s.to_csv(f, index=False); print("written", f, "mean %.4f" % s.attrition.mean())
np.savez(D + "f17.npz", oof=o17, test=t17); np.savez(D + "f18.npz", oof=o18, test=t18); print(pd.DataFrame({"15": f15["test"], "17": t17, "Solus": st, "18": t18}).corr("spearman").round(6).to_string()); print("the same on train\n", pd.DataFrame({"15": f15["oof"], "17": o17, "Solus": so, "18": o18}).corr("spearman").round(6).to_string())
