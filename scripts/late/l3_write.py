"""File 20 = file 17 with 51 readers. File 21 = file 18 with 51 readers: 30 % file 20 + 70 % the two public stacks of anshumansingh001. Same recipe as last_day/u13_write.py, nothing chosen again. python l3_write.py [write]"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../last_day"))
from gate13 import *; import pandas as pd; N = R + "bank_new/anshuman375/"; A1 = "Arm1_Anchor_Plus_361v3_BlendMT_"; ld = lambda f: np.load(N + f, allow_pickle=False).ravel().astype(np.float64)
z = [np.load(D + f"f20_{w}.npz") for w in ("13", "14")]; o20, t20 = [np.mean([a[k] for a in z], 0) for k in ("oof", "test")]; f17, f18 = np.load(D + "f17.npz"), np.load(D + "f18.npz")
def rank_to(v, ref): o = np.empty(len(v)); o[np.argsort(v, kind="stable")] = np.sort(ref); return o
def by_fold(v, ref):
    o = np.empty(n)
    for k in range(5): r = fold == k; o[r] = rank_to(v[r], ref[r])
    return o
S = [("375v2_Track_16u_" + A1), ("t22/375v2_Track_22u_" + A1)]
def mix(o, t): so = np.mean([by_fold(ld(s + "oof.npy"), o) for s in S], 0); st = np.mean([rank_to(ld(s + "test.npy"), t) for s in S], 0); return .3 * o + .7 * so, .3 * t + .7 * st
chk = mix(f17["oof"], f17["test"]); print("the recipe gives file 18 again: train %.1e, test %.1e" % (np.abs(chk[0] - f18["oof"]).max(), np.abs(chk[1] - f18["test"]).max())); o21, t21 = mix(o20, t20)
three = lambda f: sum(np.load(D + f.format(w))["O"].astype(np.float64) for w in ("13", "14")) / 2; a, b = three("u7_{}n_own.npz"), three("f20_{}.npz"); SP = [fold.astype(int), np.asarray(splits(7)).astype(int), np.asarray(splits(17)).astype(int)]
d = np.array([[auc_(b[s][SP[s] == k], y[SP[s] == k]) - auc_(a[s][SP[s] == k], y[SP[s] == k]) for k in range(5)] for s in range(3)]) * 1e5; print("own stack, 51 against 19 readers, three splits:", " | ".join(f"{v.mean():+.2f} {int((v > 0).sum())}/5" for v in d))
for nm, o, ref, rn in (("file 20", o20, f17["oof"], "file 17"), ("file 21", o21, f18["oof"], "file 18")): e = (fauc(o) - fauc(ref)) * 1e5; print(f"{nm} CV {fauc(o).mean():.6f} | {rn} {fauc(ref).mean():.6f} | gain {e.mean():+.2f} ({int((e > 0).sum())}/5: {e.round(1).tolist()})")
print("rank correlation on test: 20 and 17 %.6f, 21 and 18 %.6f" % tuple(pd.Series(u).corr(pd.Series(v), method="spearman") for u, v in ((t20, f17["test"]), (t21, f18["test"])))); np.savez(D + "f20.npz", oof=o20, test=t20); np.savez(D + "f21.npz", oof=o21, test=t21)
if "write" in sys.argv[1:]:
    smp = pd.read_csv(R + "data/sample_submission.csv"); old = pd.read_csv(R + "subs/18_mix_with_public_solus.csv"); assert (old.id == smp.id).all()
    for nm, t in (("20_own_stack_51_readers", t20), ("21_mix_51_readers", t21)):
        f = R + f"subs/{nm}.csv"; assert not os.path.exists(f); s = pd.DataFrame({"id": smp.id, "attrition": 1 / (1 + np.exp(-t))}); assert list(s.columns) == list(smp.columns) and len(s) == 299867 and s.attrition.between(0, 1).all() and not s.isna().any().any() and s.attrition.nunique() > 290000; s.to_csv(f, index=False); print("written", f, "mean %.4f" % s.attrition.mean())
