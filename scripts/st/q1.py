from quick import *
t0 = time.time(); src = np.array([x.split(":")[0] for x in NM]); M = np.where((src != "te") & (src != "tok"))[0]; A = [i for i in M if src[i] in ("ours", "mamarin", "dimitrios", "vedant", "next2060", "yekenot", "samet")]; B = [i for i in M if src[i] in ("ours", "mamarin", "dimitrios", "vedant", "next2060", "yekenot", "samet", "giraffe")]; F = np.arange(len(NM))
b = cv(ridge(.02), A, show="71 members, ridge 0.02")
for nm, S in (("105", B), ("148", M), ("236 with rates and token evidence", F)):
    for C in (.1, .02, .005, .001): cv(ridge(C), S, base=b, show=f"{nm}, ridge {C}")
H, c = centred(np.arange(20), F); h, V = np.linalg.eigh(H); z = (V.T @ c) / np.sqrt(h); o = np.argsort(-h)
print("\nsize of direction | mean z^2 (1 = pure noise), all 236 columns")
for a, e in ((0, 1), (1, 5), (5, 10), (10, 20), (20, 40), (40, 60), (60, 80), (80, 110), (110, 140), (140, 170), (170, 200), (200, 236)): i = o[a:e]; print(f"{a:>4}-{e:<4} eigen {h[i].min():>10.0f} .. {h[i].max():<10.0f} mean z^2 {np.mean(z[i] ** 2):8.2f}  median {np.median(z[i] ** 2):.2f}")
print("%.0f s" % (time.time() - t0))
