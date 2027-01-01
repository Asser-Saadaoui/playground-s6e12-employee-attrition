import sys; from leak4 import *
a, b = int(sys.argv[1]), int(sys.argv[2]); rows = []
for i in range(a, len(names), b):
    o = np.asarray(O[:, i], float); o = o * (s0.std() / o.std()); o = o - o.mean() - (s0 - s0.mean()); d = dict(member=names[i], auc=auc(o + s0))
    for tag, fo, NF in (("5", fold, 5), ("10", f10, 10)):
        for t2, cs in (("one", one), ("pairs", two[::2])): d[t2 + tag], d[t2 + tag + "_z"] = test(o, cs, fo, NF)
    rows.append(d)
pd.DataFrame(rows).to_csv(f"leak4_{a}.csv", index=False)
