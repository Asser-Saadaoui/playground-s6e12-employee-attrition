from fast import *
O = np.load(R + "st/O.npy", mmap_mode="r"); names = json.load(open(R + "st/names.json")); src = np.array([x.split(":")[0] for x in names]); t0 = time.time()
A = list(np.where(np.isin(src, ["ours", "mamarin", "dimitrios", "vedant", "next2060", "yekenot", "samet"]))[0])
G = {k: [i for i, x in enumerate(names) if f"giraffe_{k}_" in x] for k in ("k34", "k52", "k50")}
p0, f0 = nested(np.asarray(O[:, A])); S = {"base": p0}
for k, v in G.items(): S[k], _ = nested(np.asarray(O[:, A + v]))
np.savez(R + "st/e3.npz", **{k: v.astype(np.float32) for k, v in S.items()})
w = fit_lr(np.asarray(O[:, A + G["k34"]]), y, 0.02); print("weights of the pair k34:", dict(zip([names[i] for i in G["k34"]], w[-3:-1].round(3))), "| largest others", {names[(A + G['k34'])[j]]: round(w[j], 3) for j in np.argsort(-np.abs(w[:-3]))[:6]})
g7 = splits(7)
for k in G:
    d = S[k] - p0; print(f"\n{k}: change in log-odds: sd {d.std():.4f}, max {np.abs(d).max():.3f}")
    # does the change point to the label beyond what the base says?
    q = 1 / (1 + np.exp(-p0)); e = y - q
    print("   correlation of the change with the base's error:", round(np.corrcoef(d, e)[0, 1], 5), "| per meta part", [round(np.corrcoef(d[g7 == j], e[g7 == j])[0, 1], 4) for j in range(5)], "| per original fold", [round(np.corrcoef(d[fold == j], e[fold == j])[0, 1], 4) for j in range(5)])
    b = pd.qcut(np.abs(d), [0, .5, .9, .99, .999, 1], labels=False); print("   by size of the change:", [(int((b == j).sum()), round(float((d * e)[b == j].sum()), 1), round(np.corrcoef(d[b == j], e[b == j])[0, 1], 4)) for j in range(5)])
    # by position in the file
    blk = np.arange(n) * 10 // n; print("   by position in the file:", [round(np.corrcoef(d[blk == j], e[blk == j])[0, 1], 4) for j in range(10)])
print("%.0f s" % (time.time() - t0))
