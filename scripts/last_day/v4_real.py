"""The public files fitted to the leaderboard, rebuilt and checked by their published checksums, and what our own 18 public scores add. Sources: rankings V36, V38, V40 by sameershaikh27 (CC0), score grid by fujunhao919 (CC BY 4.0),
midpoint by akibshaikh07, step by angjustinl, tilt by actuallyhrishi."""
from v1_lib import *; from v1_lib import R, D; import pandas as pd; from hashlib import sha256; from scipy.special import ndtri
B = R + "bank_new/lbfit/"; s = lambda a: 1 / (1 + np.exp(-a)); rank = lambda a: np.argsort(np.argsort(a, kind="stable"), kind="stable"); H = lambda r: sha256(np.argsort(r).astype("<i4").tobytes()).hexdigest()
ids = pd.read_csv(R + "subs/13_clean62_readers.csv").id.to_numpy(); n = len(ids); assert np.array_equal(ids, np.arange(699689, 999556))
def read(f): d = pd.read_csv(f, float_precision="round_trip").sort_values("id"); assert np.array_equal(d.id, ids); return d.iloc[:, 1].to_numpy(float)
r36, r38, r40 = [rank(read(B + f"ckpt/v{v}.csv")) for v in (12, 14, 16)]; z = ndtri((np.arange(n) + .5) / n)
with np.load(B + "five/five_fits.npz", allow_pickle=False) as f: grid = np.sort(np.mean([f[k] for k in ("low", "main", "high", "orig", "flat")], axis=0)); prob = f["probability_grid"]
mid = np.lexsort((r36, z[r36] + z[r40])).argsort(); dr = grid[mid] - grid[r38]; base = rank(grid[mid] + 2.5 * dr); assert H(base) == "51b601fcbfc13867a990ef92b693a171625a749cbda1ad4aa5e9b949cb16c610"
step4 = grid[mid] + 4 * dr; tilt = rank(step4 + .25 * (grid[r40] - grid[r36])); assert H(tilt) == "5eda6f3ee117d41f2c41e73da9602cf55b28d33390422c70effc9c04a9497ed6"
F = grid[tilt]   # the file with 0.84630, as log-odds
SUBS = dict(zip(["01_stack", "02_public16_ours", "03_stack46", "04_stack100", "05_stack100_tokens", "06_clean74", "07_small4_alone", "08_own_only", "09_clean62", "10_wide122", "11_clean62_reader3", "12_wide122_reader3", "13_clean62_readers", "14_wide122_readers", "15_family_penalties", "16_blend_three_public_stacks", "17_two_gam_networks", "18_mix_with_public_solus"],
    [.83778, .83861, .83886, .83881, .83879, .83885, .83844, .83852, .83888, .83887, .83890, .83888, .83897, .83893, .83899, .83898, .83903, .83920]))
near = {"V36": (grid[r36], .84625), "V38": (grid[r38], .84625), "midpoint": (grid[mid], .84626), "half step": (grid[mid] + .5 * dr, .84627), "step 2.5": (grid[mid] + 2.5 * dr, .84629), "step 4": (step4, .84629), "step 4 normal": (z[mid] + 4 * (z[mid] - z[r38]), .84629), "damped": (grid[mid] + 5 * dr / (1 + abs(dr) / np.quantile(abs(dr), .9)), .84628)}
if __name__ == "__main__": print("the 0.84630 order is rebuilt exactly; probabilities", prob[:2], prob[-2:], "| log-odds grid", grid[[0, n // 2, -1]].round(2), "| public mean", s(F).mean().round(4))
