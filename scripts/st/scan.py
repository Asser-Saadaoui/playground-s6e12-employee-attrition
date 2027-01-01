"""Second-level leak scan. For member m and each of the 10 parts: regress m on the other members inside the part. The piece (part weights - mean weights) x others
should have nothing to do with the labels of the part. If m was fitted (without this part) on columns that are also in the stack, that piece points AWAY from the part's labels."""
from expect import *
from leak4 import f10
def scan(X, r, s, nk, F=10, fo=None, ridge=1e-7):
    fo = f10 if fo is None else fo; p = X.shape[1]; Z = np.hstack([X, np.ones((len(X), 1), np.float32)]).astype(np.float64); W = np.zeros((F, p + 1, p)); idx = [np.where(fo == k)[0] for k in range(F)]
    for k in range(F):
        G = Z[idx[k]].T @ Z[idx[k]] / len(idx[k]); P_ = np.linalg.inv(G + ridge * np.eye(p + 1)); w = -P_[:, :p] / np.diag(P_)[:p]; w[np.arange(p), np.arange(p)] = 0; W[k] = w
    Wm = W.mean(0); num, den, own = np.zeros(p), np.zeros(p), np.zeros(p); vd, vi = np.zeros(p), np.zeros(p)
    for k in range(F):
        A = Z[idx[k]]; d = A @ (W[k] - Wm); d -= d.mean(0); num += d.T @ r[idx[k]]; den += (d ** 2).T @ s[idx[k]]; vd += (d ** 2).sum(0); e = A[:, :p] - A @ W[k]; vi += (e ** 2).sum(0)
    return pd.DataFrame(dict(member=nk, z=num / np.sqrt(den), sd_part=np.sqrt(vd / len(X)), sd_own=np.sqrt(vi / len(X))))
if __name__ == "__main__":
    t0 = time.time(); A = np.load(R + "st/AX.npy", mmap_mode="r"); nk, sk = json.load(open(R + "st/ax.json")); sk = np.array(sk); tok = np.array([x.startswith("tok") for x in nk]); b46 = [i for i in range(len(nk)) if sk[i] in ("ours", "mamarin", "dimitrios", "vedant")]; X46 = np.asarray(A[:, b46]); w = fit_lr(X46, y, .02); z = X46 @ w[:-1] + w[-1]; q = 1 / (1 + np.exp(-z.astype(np.float64))); r, s = y - q, q * (1 - q)
    allm = [i for i in range(len(nk)) if not tok[i]]; a = scan(np.asarray(A[:, allm]), r, s, [nk[i] for i in allm]); b = scan(np.asarray(A), r, s, nk); a = a.merge(b[["member", "z"]].rename(columns={"z": "z_with_tokens"}), on="member"); a["src"] = a.member.str.split(":").str[0]; a.to_csv(R + "st/scan.csv", index=False)
    print("negative z = points away from the own labels (leak through the stack)"); print(a.sort_values("z").head(30).round(3).to_string(index=False)); print("..."); print(a.sort_values("z").tail(5).round(3).to_string(index=False)); print(a.groupby("src").z.agg(["median", "min", "max"]).round(1).to_string()); print("tokens themselves: min z %.1f" % b[b.member.str.startswith("tok")].z.min(), "%.0f s" % (time.time() - t0))
