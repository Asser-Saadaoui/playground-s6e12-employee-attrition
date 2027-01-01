"""How different are the members' disagreements on train (one model per row) and test (mean of the fold models)? No labels used."""
from fast import *
t0 = time.time(); names = json.load(open(R + "st/names.json")); src = np.array([x.split(":")[0] for x in names]); O, T = np.asarray(np.load(R + "st/O.npy", mmap_mode="r")), np.asarray(np.load(R + "st/T.npy", mmap_mode="r"))
keep = [i for i in range(148) if src[i] not in ("jinusun", "goodpjw2008")]; A, B = O[:, keep], T[:, keep]; w = fit_lr(A, y, .1); z, zt = A @ w[:-1] + w[-1], B @ w[:-1] + w[-1]
rows = []
for j, i in enumerate(keep):
    a, b = A[:, j].astype(float), B[:, j].astype(float); q = np.polyfit(z, a, 1); d = a - np.polyval(q, z); qt = np.polyfit(zt, b, 1); dt = b - np.polyval(qt, zt); rows.append((names[i], d.std(), dt.std(), (dt.std() / d.std()) ** 2, w[j]))
d = pd.DataFrame(rows, columns=["member", "sd_train", "sd_test", "var_ratio", "weight"]); d["src"] = d.member.str.split(":").str[0]
print(d.sort_values("var_ratio").round(3)[["member", "sd_train", "sd_test", "var_ratio", "weight"]].to_string(index=False, max_rows=70)); print("stack spread: train %.4f test %.4f | sum of |w| %.2f | %.0f s" % (z.std(), zt.std(), np.abs(w[:-1]).sum(), time.time() - t0))
