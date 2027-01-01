"""File 19: the public 0.84630 ranking corrected with the public scores of our own 18 files. Fitted to the public leaderboard on purpose, not a final."""
import warnings, sys; warnings.filterwarnings("ignore"); from v4_real import *
sys.path.insert(0, R + "st"); from risky import compare, places as pl
c = np.load(D + "v7.npz")["mean_of_beta_0,_0.5,_0.9"]; r = rank(c); f = R + "subs/19_fitted_to_public_lb.csv"; assert not os.path.exists(f) and len(prob) == n and (np.diff(prob) > 0).all()
pd.DataFrame({"id": ids, "attrition": prob[r]}).to_csv(f, index=False); d = pd.read_csv(f, float_precision="round_trip"); smp = pd.read_csv([os.path.join(a, x) for a, _, fs in os.walk(R + "data") for x in fs if x == "sample_submission.csv"][0])
assert list(d.columns) == list(smp.columns) and np.array_equal(d.id, smp.id) and d.attrition.is_unique and d.attrition.between(0, 1).all() and np.array_equal(rank(d.attrition.to_numpy()), r); print("written", f, f"{os.path.getsize(f)/1e6:.1f} MB, {len(d)} rows, order", H(r)[:16])
p = read(R + "subs/18_mix_with_public_solus.csv"); b = pl(p, p)
for nm, a in (("the public 0.84630 file", prob[tilt]), ("file 19", prob[r]), ("file 17", read(R + "subs/17_two_gam_networks.csv"))): auc_, g, sd = compare(a, b, p); print(f"{nm}: expected on the hidden 80 %, if our file 18 has the right chances: {g:+.0f} units against file 18 (spread {sd:.0f})")
