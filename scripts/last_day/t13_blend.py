"""How much weight for honest external stacks? Each file = best possible score + own error. 4 G_ij = error of the difference between two files (measured on test, no labels).
E0 = error of our file that others do not share. Public scores estimate it: public_i - public_ours = 2 E0 - 4 G_i0, each with noise sqrt(8 G / 60000)."""
from gate13 import *; import pandas as pd; from t4_far import match, ID; from scipy.optimize import minimize
N = R + "bank_new/"; s15 = np.load(D + "f15.npz")["test"].astype(np.float64); rk = lambda v: np.argsort(np.argsort(v, kind="stable"), kind="stable"); ref = np.sort(s15); m_ = lambda v: ref[rk(np.asarray(v, np.float64))]
F = {"ours 15": None, "dhananjay": ("stack_dhananjay/stack_test.csv", .83893), "firefox0331": ("stack_firefox/submission.csv", None), "next2060": ("x_next2060/submission.csv", .83886), "davutkursun": ("x_davut/submission.csv", None), "queyrusi": ("x_queyrusi/submission.csv", .83890), "jinusun": ("x_jinusun/submission.csv", .83888), "sadamtorres": ("x_sadam/submission.csv", .83882), "mega224": ("x_mega224/submission.csv", .83885)}
F = {k: v for k, v in F.items() if v is None or (os.path.exists(N + v[0]) and not os.path.exists(N + v[0] + ".pieces"))}; S = np.stack([s15 if v is None else m_(pd.read_csv(N + v[0]).set_index("id").loc[ID].iloc[:, 0].to_numpy()) for v in F.values()]); q = 1 / (1 + np.exp(-s15)); q = q * (1 - q); K = len(F); nm = list(F)
G4 = np.array([[(q * (a - b) ** 2).mean() / 2 * 1e5 for b in S] for a in S]); est = []
print("file 15 against:", {k: round(float(G4[0, i]), 1) for i, k in enumerate(nm)})
for i, (k, v) in enumerate(F.items()):
    if v and v[1]: d = (v[1] - .83897) * 1e5; se = np.sqrt(2 * G4[0, i] * 1e-5 / 60000) * 1e5; est.append(((d + G4[0, i]) / 2, se / 2)); print(f"  {k}: public {d:+.0f} ± {se:.0f} units against ours -> our own error about {est[-1][0]:.1f} ± {est[-1][1]:.1f}")
e = np.array(est); w_ = 1 / e[:, 1] ** 2; print("our own error, all together: %.1f units (at least ± %.1f, shared noise not counted)" % ((e[:, 0] * w_).sum() / w_.sum(), (1 / w_.sum()) ** .5))
def best(E0, cap=1.):
    Ei = np.maximum(G4[0] - E0, .5); Ei[0] = E0; C = (Ei[:, None] + Ei[None] - G4) / 2; f = lambda w: w @ C @ w; r = minimize(f, np.full(K, 1 / K), bounds=[(0, 1)] * K, constraints=dict(type="eq", fun=lambda w: w.sum() - 1), method="SLSQP", options=dict(ftol=1e-12, maxiter=500)); return r.x, C
print("\nour error | best weights | expected gain over file 15 | gain of simple recipes (ours 70/60/50 %, rest shared by dhananjay, firefox, next2060)")
tri = [nm.index(k) for k in ("dhananjay", "firefox0331", "next2060")]
for E0 in (1.5, 3, 4.5, 6, 8):
    w, C = best(E0); g = []
    for a in (.7, .6, .5): v = np.zeros(K); v[0] = a; v[tri] = (1 - a) / 3; g.append(round(float(E0 - v @ C @ v), 2))
    print(f"{E0:>5} | {', '.join(f'{k} {x:.0%}' for k, x in zip(nm, w) if x > .02)} | {E0 - w @ C @ w:+.2f} | {g}")
np.savez(D + "ext15.npz", S=S, names=np.array(nm))
