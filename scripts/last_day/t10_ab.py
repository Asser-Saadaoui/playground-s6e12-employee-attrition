"""The two new GPT-2 readers (angjustinl, folds 0 and 1 only) on top of the finished stack S. One number is fitted: how far to move from S towards S + reader information.
s = S + b * (AB - best guess of AB from S and our own readers). b is learned on one of the two folds and scored on the other, so nothing is scored on its own rows."""
from gate13 import *; N = R + "bank_new/"; z = np.load(N + "angjustinl_s6e12-gpt2-field-orders/field_orders.npz", allow_pickle=False); t0 = time.time()
C = np.load(D + "combo_base.npy"); nm = json.load(open(D + "combo_names.json")); B19 = np.asarray(X0[:, nmX.index("gpt2_bag19")]); R3 = np.asarray(X0[:, nmX.index("reader3")])
def calib(s, t):
    w = np.zeros(2); A = np.stack([s, np.ones(len(s))], 1).astype(np.float64)
    for _ in range(20): q = 1 / (1 + np.exp(-(A @ w))); H = (A * (q * (1 - q))[:, None]).T @ A; w += np.linalg.solve(H, A.T @ (t - q))
    return w
for i in (0, 7):
    S = np.zeros(n); W = {}
    for k in (0, 1): r = fold == k; w = calib(C[i][r].astype(np.float64), y[r].astype(float)); S[r] = C[i][r] * w[0] + w[1]
    out = []; betas = []
    def parts(k):
        r = np.where(fold == k)[0]; ab = np.stack([(z[f"{v}_valid_{k}"] - z[f"{v}_valid_{k}"].mean()) / z[f"{v}_valid_{k}"].std() for v in "AB"], 1).mean(1).astype(np.float64); s = S[r]; q = 1 / (1 + np.exp(-s)); v = q * (1 - q); G = np.stack([np.ones(len(r)), s, B19[r], R3[r]], 1); g = np.linalg.solve((G * v[:, None]).T @ G, (G * v[:, None]).T @ ab); e = ab - G @ g; return r, s, e, q, v, g
    P = {k: parts(k) for k in (0, 1)}
    for a, b in ((0, 1), (1, 0)):
        r, s, e, q, v, g = P[a]; beta = float(e @ (y[r] - q) / (e * v * e).sum()); z_ = float(e @ (y[r] - q) / np.sqrt((e * v * e).sum())); r2, s2, e2, _, _, _ = P[b]; base = auc_(s2, y[r2]); out.append([(auc_(s2 + c * e2, y[r2]) - base) * 1e5 for c in (beta, .5 * beta, .3, .15)]); betas.append((round(beta, 3), round(z_, 1)))
    print(f"on top of '{nm[i]}': strength learned on fold 0 and 1: {betas} (second number = z) | gain on the OTHER fold: learned {np.round([o[0] for o in out], 2).tolist()}, half {np.round([o[1] for o in out], 2).tolist()}, fixed .3 {np.round([o[2] for o in out], 2).tolist()}, fixed .15 {np.round([o[3] for o in out], 2).tolist()} [{time.time() - t0:.0f} s]", flush=True)
print("order B:", list(z["order_b"])[:6] if "order_b" in z.files else [k for k in z.files if "order" in k])
