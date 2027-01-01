"""Real files: starting belief = the 0.84630 file (+ beta * (file 18 - file 15)), corrected with every public score I can verify: our 18 files, the steps around the 0.84630 file, and the rank fits of fujunhao919 (rebuilt, checksums compared)."""
import warnings; warnings.filterwarnings("ignore"); from v4_real import *
Z = {k: np.load(B + f"five/{k}.npz", allow_pickle=False) for k in ("five_fits", "four_updates", "projected_fits", "three_views")}; F0 = np.mean([Z["five_fits"][k] for k in ("low", "main", "high", "orig", "flat")], 0); G = F0 + Z["four_updates"]["change"].mean(0)
h = Z["projected_fits"]["center"] + .7 * (Z["projected_fits"]["correction_29"] + Z["projected_fits"]["correction_30"]) / 2; V4 = Z["three_views"]["center"] + .8 * Z["three_views"]["adjustments"].mean(0)
print("checksums of the public fits:", [H(rank(a)).startswith(d) for a, d in ((F0, "1d1669984a1a7840"), (G, "8afa7c2bf820c4d2"), (h, "70842734e1c78006"))])
fits = {"fu five fits": (F0, .84576), "fu four updates": (G, .84605), "fu projected": (h, .84622), "fu trial": (Z["three_views"]["trial"], .84622), "fu three views": (V4, .84624)}
own = {k: (read(R + f"subs/{k}.csv"), a) for k, a in SUBS.items()}; allf = {**own, **fits, **near, "tilt 0.84630": (F, .84630)}; N = list(allf); O = [order(a[0]) for a in allf.values()]; S = np.array([a[1] for a in allf.values()]); iF = len(N) - 1
hon = lambda k: np.log(own[k][0] / (1 - own[k][0])); Dn = hon("18_mix_with_public_solus") - hon("15_family_penalties"); f = F - F.mean()
def belief(b, k=1.0):
    x = k * f + b * Dn; c = -1.5
    for _ in range(30): q = s(x + c); c -= (q.mean() - .1779) / (q * (1 - q)).mean()
    return s(x + c)
P = lambda r, u, v: (auc(order(r), u, v) - auc(O[iF], u, v)) * 1e5; T = {}; cand = {}; post = {}
for b in (0, .5, .9):
    q = belief(b); T[f"miss, beta {b}"] = ((S - np.array([auc(o, q, 1 - q) for o in O])) * 1e5).round(1); u, v, lam = fit(O, S, q, rounds=5); cand[f"beta {b}"] = np.log(u / v); post[f"beta {b}"] = (u, v)
print(pd.DataFrame({"public": S, **T}, index=N).to_string())
# the same with less information, to see how much the promise depends on it
own_i = list(range(18)) + [iF]; no18 = [i for i in range(len(N)) if i != 17]
for nm, idx, b in (("only our scores", own_i, 0), ("without file 18's score", no18, 0), ("without file 18's score, beta 0.9", no18, .9)): u, v, _ = fit([O[i] for i in idx], S[idx], belief(b), rounds=5); post[nm] = (u, v); cand[nm] = np.log(u / v)
g = lambda a: grid[rank(a)]; cand["mean of beta 0, 0.5, 0.9"] = np.mean([g(cand[f"beta {b}"]) for b in (0, .5, .9)], 0); cand["mean, 75 % of the way"] = F + .75 * (cand["mean of beta 0, 0.5, 0.9"] - F); cand["F + 0.5 (18 - 15)"] = F + .5 * Dn
print("\npredicted gain over 0.84630 in units of 0.00001; rows = file, columns = who predicts"); print(pd.DataFrame({m: {c: round(P(cand[c], *post[m]), 1) for c in cand} for m in post}).to_string())
c = cand["mean of beta 0, 0.5, 0.9"]; mv = np.abs(rank(c) - tilt); print("\nplaces moved: median %d, 95th percentile %d | rank correlation with the public file %.6f, with file 18 %.6f (public file with file 18: %.6f)" % (np.median(mv), np.percentile(mv, 95), *[np.corrcoef(rank(a), rank(b))[0, 1] for a, b in ((c, F), (c, own["18_mix_with_public_solus"][0]), (F, own["18_mix_with_public_solus"][0]))]))
np.savez(D + "v7.npz", **{k.replace(" ", "_").replace("%", "pc"): v for k, v in cand.items()})
