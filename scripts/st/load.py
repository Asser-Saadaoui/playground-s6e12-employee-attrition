"""Collect every member once: log-odds, standardised. Writes O.npy (n, p), T.npy (m, p), names.json"""
from fast import *
import pyarrow.parquet as pq
names, O, T = [], [], []
def add(src, name, o, t):
    o, t = np.asarray(o, np.float64).ravel(), np.asarray(t, np.float64).ravel(); assert len(o) == n and len(t) == m and np.isfinite(o).all() and np.isfinite(t).all(), name
    if min(o.min(), t.min()) >= 0 and max(o.max(), t.max()) <= 1:
        c = lambda v: np.log(np.clip(v, 1e-6, 1 - 1e-6) / (1 - np.clip(v, 1e-6, 1 - 1e-6))); o, t = c(o), c(t)
    a, b = standard(o, t); names.append(f"{src}:{name}"); O.append(a); T.append(b)
B = R + "bank/"
z = np.load(R + "oof/01_baselines.npz")
for k in ("points", "stumps", "trees"): add("ours", k, z["oof_" + k], z["test_" + k])
a, b = pd.read_parquet(B + "oof.parquet"), pd.read_parquet(B + "test.parquet")
for k in b.columns.drop("id"): add("mamarin", k, a[k], b[k])
a, b = (pd.read_parquet(B + f"dimitriostsiakoulias/{p}_predictions.parquet") for p in ("oof", "test"))
for k in b.columns.drop("id"): add("dimitrios", k, a[k], b[k])
a, b = (pd.read_parquet(B + f"vedant26s/gpt2_{p}.parquet") for p in ("oof", "test")); add("vedant", "gpt2", a.gpt2_llr, b.gpt2_llr)
J = B + "next2060_s6e12-oof-judge/"
a, b = pd.read_csv(J + "base_oof.csv"), pd.read_csv(J + "base_test.csv"); assert (a.fold == fold).all()
for k in b.columns.drop("id"): add("next2060", k, a[k], b[k])
a, b = pd.read_csv(J + "gpt2_own_oof.csv"), pd.read_csv(J + "gpt2_own_test.csv"); add("next2060", "gpt2_own", a.gpt2_llr, b.gpt2_llr)
a, b = pd.read_csv(J + "yekenot_realmlp_oof.csv"), pd.read_csv(J + "yekenot_realmlp_test.csv"); add("yekenot", "realmlp", a.attrition, b.attrition)
J = B + "next2060_s6e12-next2060-oof/"; a, b = pd.read_csv(J + "oof.csv"), pd.read_csv(J + "test.csv"); assert (a.fold == fold).all()
for k in ("glmboost_pair", "tabm", "glmboost_pair_xgb"): add("next2060", k, a[k], b[k])
k = [f"realmlp_dec1_s{s}" for s in range(42, 47)]; add("next2060", "realmlp_dec1_mean5", a[k].mean(axis=1), b[k].mean(axis=1))
for src, d, skip in (("giraffe", "superduperspacezebra_s6e12-giraffe-pure-oof-bank", ("_v4_", "_v5_", "_v6_", "blend")), ("samet", "sametsssx_s6e12-oof-bank-glmboost-token-te", ("tokllr",)), ("jinusun", "jinusun", ()), ("goodpjw2008", "goodpjw2008", ())):
    for f in sorted(glob.glob(B + d + "/*_oof.npy")):
        t = f.replace("_oof.npy", "_test.npy"); k = os.path.basename(f)[:-8]
        if os.path.exists(t) and not any(s in k for s in skip): add(src, k, np.load(f, allow_pickle=False), np.load(t, allow_pickle=False))
np.save(R + "st/O.npy", np.stack(O, 1)); np.save(R + "st/T.npy", np.stack(T, 1)); json.dump(names, open(R + "st/names.json", "w"))
print(len(names), "members"); print(pd.Series([x.split(":")[0] for x in names]).value_counts().to_string())
