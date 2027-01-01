"""How to mix our stack with the two Solus stacks. Weights chosen on four folds, scored on the fifth."""
from gate13 import *; t0 = time.time(); N = R + "bank_new/anshuman375/"; A1 = "Arm1_Anchor_Plus_361v3_BlendMT_oof.npy"
o17 = sum(np.load(D + f"u7_{w}n_own.npz")["O"][0].astype(np.float64) for w in ("13", "14")) / 2; f15 = np.load(D + "f15.npz")["oof"].astype(np.float64)
def rank_to(v, ref):
    o = np.empty(n)
    for k in range(5): r = np.where(fold == k)[0]; o[r[np.argsort(v[r], kind="stable")]] = np.sort(ref[r])
    return o
s16, s22 = [rank_to(np.load(N + f).ravel().astype(np.float64), o17) for f in ("375v2_Track_16u_" + A1, "t22/375v2_Track_22u_" + A1)]; b17, b15 = fauc(o17), fauc(f15); sh = lambda x: f"{x.mean() * 1e5:+6.2f} ({(x > 0).sum()}/5: {' '.join(f'{v * 1e5:+.0f}' for v in x)})"
print("file 15 %.6f | new stack 17 %.6f, %s" % (b15.mean(), b17.mean(), sh(b17 - b15))); G = {}
for a in np.arange(0, 1.01, .1):
    for b in (0, .5, 1): G[round(a, 1), b] = fauc((1 - a) * o17 + a * ((1 - b) * s16 + b * s22)) if a or not b else b17
print("share of Solus | only 16u | both halves | only 22u   (gain over our new stack, units)")
for a in np.arange(.1, 1.01, .1): print(f"  {a:.0%}: " + " | ".join(sh(G[round(a, 1), b] - b17) for b in (0, .5, 1)))
ks = list(G); M = np.array([G[k] for k in ks]); pick = [int(np.argmax(np.delete(M, k, 1).mean(1))) for k in range(5)]; nest = np.array([M[pick[k], k] for k in range(5)]); print("weights chosen on the other four folds:", [ks[p] for p in pick], "| honest gain over 17:", sh(nest - b17), "| over file 15:", sh(nest - b15), "| CV %.6f" % nest.mean())
rng = np.random.default_rng(0); mix = .3 * o17 + .7 * (s16 + s22) / 2; d = []
for _ in range(60): r = rng.integers(0, n, 140000); d.append((auc_(mix[r], y[r]) - auc_(o17[r], y[r])) * 1e5)
print("bootstrap, 140,000 rows: 70 %% mix minus ours %+.1f, sd %.1f (all rows: sd about %.1f)" % (np.mean(d), np.std(d), np.std(d) * (140000 / n) ** .5)); print("rank correlation 16u / 22u %.6f, ours / 16u %.6f, ours / 22u %.6f" % tuple(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1] for a, b in ((s16, s22), (o17, s16), (o17, s22))), "[%.0f s]" % (time.time() - t0))
