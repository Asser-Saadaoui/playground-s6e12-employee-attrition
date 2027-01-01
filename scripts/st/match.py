"""Is a member's test file the same function of the inputs as its train file (apart from noise)? Regress both on the same label-free functions of the inputs and compare."""
from expect import *
def phi():
    p = R + "st/phi.npz"
    if not os.path.exists(p):
        tr, te = pd.read_csv(R + "data/train.csv"), pd.read_csv(R + "data/test.csv"); F = [c for c in te.columns if c != "id"]; num = [c for c in F if tr[c].dtype.kind in "if"]; a = pd.concat([tr[F], te[F]], ignore_index=True); Z = a[num].to_numpy(float); Z = (Z - Z[:n].mean(0)) / Z[:n].std(0); D = pd.get_dummies(a[[c for c in F if c not in num]].astype(str), drop_first=True).to_numpy(float); X = np.hstack([Z, Z ** 2 - 1, D]); mu = X[:n].mean(0)
        from sklearn.linear_model import LogisticRegression
        s = LogisticRegression(C=1., max_iter=300).fit(X[:n], y).decision_function(X); s = (s - s[:n].mean()) / s[:n].std(); kn = np.quantile(s[:n], np.linspace(.02, .98, 9)); H = np.stack([np.maximum(s - k, 0) for k in kn[1:-1]], 1); Q = np.hstack([np.ones((len(s), 1)), s[:, None], H, X]); np.savez(p, tr=Q[:n].astype(np.float32), te=Q[n:].astype(np.float32))
    z = np.load(p); return z["tr"], z["te"]
if __name__ == "__main__":
    t0 = time.time(); S7 = ("ours", "mamarin", "dimitrios", "vedant", "next2060", "yekenot", "giraffe", "samet", "jinusun", "goodpjw2008"); A, B, nk, sk = load(S7, tokens=True, drop=()); Q, Qt = phi(); print(Q.shape, "%.0f s" % (time.time() - t0), flush=True)
    G, Gt = (Q.T.astype(np.float64) @ Q) / n, (Qt.T.astype(np.float64) @ Qt) / m; r = 1e-6 * np.eye(len(G)); c, ct = np.linalg.solve(G + r, (Q.T.astype(np.float64) @ A) / n), np.linalg.solve(Gt + r, (Qt.T.astype(np.float64) @ B) / m)
    rs, rst = (A - Q @ c.astype(np.float32)).std(0), (B - Qt @ ct.astype(np.float32)).std(0); D = ct - c; gap = Q @ D.astype(np.float32); g0 = gap.mean(0); s = Q[:, 1]; slope = ((gap - g0) * s[:, None]).mean(0) / ((A - A.mean(0)) * s[:, None]).mean(0); exp_noise = np.sqrt(Q.shape[1] * (rs ** 2 / n + rst ** 2 / m)); d = pd.DataFrame(dict(member=nk, offset=g0, slope_pct=slope * 100, gap_sd=gap.std(0), noise=exp_noise, ratio=gap.std(0) / exp_noise, rest_tr=rs, rest_te=rst))
    d["src"] = sk; d.to_csv(R + "st/match.csv", index=False); print(d.sort_values("ratio", ascending=False)[["member", "offset", "slope_pct", "gap_sd", "noise", "ratio", "rest_tr", "rest_te"]].head(40).round(4).to_string(index=False)); print("median ratio by source:", d.groupby("src").ratio.median().round(2).to_dict()); t = d[d.member.str.startswith("tok")]; print("tokens: ratio median %.2f max %.2f, slope %% median %.2f" % (t.ratio.median(), t.ratio.max(), t.slope_pct.median()), "%.0f s" % (time.time() - t0))
