"""Members on the TRAIN scale: train rows standardised inside the folds of the member, test rows with the mean of those fold means and spreads. Writes O2.npy, T2.npy, scale.csv"""
from fast import *
import pyarrow.parquet as pq
names, O, T, info = [], [], [], []
from leak4 import f10
_l = pd.concat([pd.read_csv(f) for f in glob.glob(R + "st/leak4_[0-3].csv")]).set_index("member"); TEN = set(_l.index[_l.one10 > 1.35 * _l.one5])
def add(src, name, o, t):
    o, t = np.asarray(o, np.float64).ravel(), np.asarray(t, np.float64).ravel(); assert len(o) == n and len(t) == m and np.isfinite(o).all() and np.isfinite(t).all(), name
    if min(o.min(), t.min()) >= 0 and max(o.max(), t.max()) <= 1:
        c = lambda v: np.log(np.clip(v, 1e-6, 1 - 1e-6) / (1 - np.clip(v, 1e-6, 1 - 1e-6))); o, t = c(o), c(t)
    k = f"{src}:{name}"; fo, F = (f10, 10) if k in TEN else (fold, 5); cnt = np.bincount(fo, minlength=F); mu = np.bincount(fo, o, F) / cnt; sd = np.sqrt(np.bincount(fo, (o - mu[fo]) ** 2, F) / cnt)
    names.append(k); O.append(((o - mu[fo]) / sd[fo]).astype(np.float32)); T.append(((t - mu.mean()) / sd.mean()).astype(np.float32))
    v = 1 / (1 + np.exp(-o)); info.append((k, F, mu.mean(), mu.std(), sd.mean(), sd.std() / sd.mean(), t.mean(), t.std() / sd.mean(), np.abs(np.quantile(v, np.linspace(.05, .95, 19)) - np.linspace(.05, .95, 19)).max()))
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
np.save(R + "st/O2.npy", np.stack(O, 1)); np.save(R + "st/T2.npy", np.stack(T, 1)); assert names == json.load(open(R + "st/names.json")); pd.DataFrame(info, columns=["member", "folds", "mean", "mean_sd_over_folds", "sd", "sd_rel_over_folds", "test_mean", "test_sd_ratio", "dist_from_uniform"]).to_csv(R + "st/scale.csv", index=False)
print(len(names), "members"); print(pd.Series([x.split(":")[0] for x in names]).value_counts().to_string())
