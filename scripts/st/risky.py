"""What would a file fitted to the public leaderboard score on private? Our honest stack gives every test row a calibrated chance of Yes (p). The expected AUC of any ranking r on hidden rows is
sum over pairs of p_i (1 - p_j) [r_i > r_j], divided by the same sum without the condition. First checked on files whose real gap we know (CV). python risky.py [folder names in bank/fitted]"""
import sys, os, numpy as np, pandas as pd
from scipy.stats import rankdata, norm, spearmanr
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"; N = 240_000
def places(r, p):
    """weighted placement of every row: share of No-weight below it, share of Yes-weight above it (ties count half)"""
    u, inv = np.unique(r, return_inverse=True); y1, y0 = np.bincount(inv, p), np.bincount(inv, 1 - p); c0, c1 = np.cumsum(y0), np.cumsum(y1)
    return ((c0 - y0 / 2) / c0[-1])[inv], ((c1[-1] - c1 + y1 / 2) / c1[-1])[inv]
def compare(r, base, p):
    """expected gap to the base and its spread on the private rows, unit 0.00001 AUC"""
    a1, a0 = places(r, p); b1, b0 = base; d1, d0 = a1 - b1, a0 - b0; m = p.mean(); g = np.average(d1, weights=p); auc = np.average(a1, weights=p)
    v = np.average((d1 - g) ** 2, weights=p) / (N * m) + np.average((d0 - g) ** 2, weights=1 - p) / (N * (1 - m)); return auc, g * 1e5, v ** .5 * 1e5
if __name__ == "__main__":
    sub = lambda n: pd.read_csv(R + f"subs/{n}.csv").iloc[:, 1].to_numpy(float); p = sub("09_clean62"); b = places(p, p); ids = pd.read_csv(R + "subs/09_clean62.csv").iloc[:, 0].to_numpy()
    y = (pd.read_csv(R + "data/train.csv", usecols=["attrition"]).attrition == "Yes").to_numpy(); o = np.load(R + "st/pair_0.npy"); q = 1 / (1 + np.exp(-o)); t = places(o, q)
    print(f"is p calibrated? train, out of fold: mean p {q.mean():.4f}, real share {y.mean():.4f}; expected AUC {np.average(t[0], weights=q):.5f}, real AUC {np.average(places(o, y.astype(float))[0], weights=y):.5f} | test: expected AUC of file 09 {np.average(b[0], weights=p):.5f}")
    print(f"\n{'file':<22} {'public':>8} {'gap in CV':>10} {'expected gap on private':>24} {'spread':>7} {'chance to beat file 09':>23} {'gain as second file':>20}")
    known = {"10_wide122": (.83887, -.8), "03_stack46": (.83886, -3.5), "08_own_only": (.83852, -37.1), "07_small4_alone": (.83844, -62), "01_stack": (.83778, -143)}
    def show(name, r, pub, cv):
        auc, g, sd = compare(r, b, p); gain = sd * (norm.pdf(g / sd) + g / sd * norm.cdf(g / sd)); print(f"{name:<22} {pub:>8} {cv:>10} {g:>24.1f} {sd:>7.1f} {norm.cdf(g / sd):>23.1%} {gain:>20.2f}", flush=True)
    for k, (pub, cv) in known.items(): show(k, sub(k), pub, cv)
    for k in sys.argv[1:]:
        d = pd.read_csv(R + f"bank/fitted/{k}/submission.csv"); d = d.set_index(d.columns[0]).loc[ids]; r = d.iloc[:, 0].to_numpy(float); show(k, r, k.split("_")[-1] if "_" in k else "?", "?"); print(f"{'':<22} rank correlation with 09: {spearmanr(r, p)[0]:.5f}")
