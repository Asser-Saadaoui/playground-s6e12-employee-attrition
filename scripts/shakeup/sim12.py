"""How many teams fall below us on private? Current S6E12 ranking + what happened to such groups before. Unit 0.00001 AUC."""
from drop import *
print("all teams, six finished competitions:")
for c in ("s6e6", "s6e7", "s6e8", "s6e9", "s6e10", "s6e11"):
    a, b, ra, rb, *_ = load(c); d = rb - ra; print(f"   {c}: {len(a)} teams, fell {np.mean(d > 0):.0%}, by more than 100 places {np.mean(d > 100):.0%}, by more than 500 {np.mean(d > 500):.0%}")
z = zipfile.ZipFile(sorted(glob.glob(os.path.dirname(os.path.abspath(__file__)) + "/now/*.zip"))[-1]); r = list(csv.DictReader(io.TextIOWrapper(z.open(z.namelist()[0]), "utf-8-sig")))
s = np.array([float(x["Score"]) for x in r]) * 1e5; us = 83888.; me = next(i for i, x in enumerate(r) if "assersaadaoui" in str(x).lower()); rng = np.random.default_rng(0)
top, mid, low = s > 84000 + .1, (s <= 84000 + .1) & (s > us + .1), s < us - .1; tie = ~top & ~mid & ~low; tie[me] = False
print(f"\nnow: top group {top.sum()}, between the group and us {mid.sum()}, same score {tie.sum()}, below {low.sum()}")
def run(safe, sd, partial, T=4000):
    """safe: share of the top group whose second final file is an honest stack; sd: spread of the public difference between two honest files; partial: share of the teams above 0.8391 whose public score is partly fitted"""
    F, M, U, R = [], [], [], []
    for _ in range(T):
        own = rng.normal(0, sd / 2 ** .5 * 1.12)                                                      # our own luck, public and private together
        true = s - us - rng.normal(0, sd / 2 ** .5, len(s)) + rng.normal(0, sd / 2 / 2 ** .5, len(s)) + own   # private distance to us
        fit = mid & (s > 83910) & (rng.random(len(s)) < partial); true[fit] = rng.normal(-20, 25, fit.sum())
        t = np.flatnonzero(top); ok = rng.random(len(t)) < safe; true[t] = np.where(ok, rng.normal(0, 12, len(t)) + own, -rng.uniform(130, 600, len(t)) + own)
        F.append((true[top] < 0).sum()); M.append((true[mid] < 0).sum()); U.append((true[low] > 0).sum()); R.append(1 + (np.delete(true, me) > 0).sum())
    q = lambda v: f"{int(np.median(v)):>4} ({int(np.quantile(v, .1))} to {int(np.quantile(v, .9))})"
    print(f"   honest second file {safe:.0%}, luck {sd:>2}, partly fitted {partial:.0%}: group below us {q(F)} | others above us that fall below {q(M)} | pass us from below {q(U)} | our place {q(R)}", flush=True)
for safe in (.14, .28, .5):
    for sd, partial in ((5, .3), (9, .5), (13, .5)): run(safe, sd, partial)
