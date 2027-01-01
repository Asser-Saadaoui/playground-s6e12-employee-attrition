"""How many teams fall between the public and the private ranking? Finished Playground competitions."""
import json, zipfile, csv, io, os, sys, glob, numpy as np
D = os.path.dirname(os.path.abspath(__file__)) + "/past/"
def load(c):
    z = zipfile.ZipFile(glob.glob(D + f"{c}/*.zip")[0]); pub = {int(r["TeamId"]): float(r["Score"]) for r in csv.DictReader(io.TextIOWrapper(z.open(z.namelist()[0]), "utf-8-sig"))}
    prv = {int(a): float(s) for a, _, s in json.load(open(D + c + ".private.json"))}; ids = [i for i in pub if i in prv]
    a, b = np.array([pub[i] for i in ids]), np.array([prv[i] for i in ids]); rk = lambda s: np.array([(s > v).sum() + 1 for v in s]) if len(s) < 100 else np.searchsorted(-np.sort(-s) * -1, -s, side="left") + 1
    return a, b, rk(a), rk(b), len(pub), len(prv)
if __name__ == "__main__":
    for c in ("s6e6", "s6e7", "s6e8", "s6e9", "s6e10", "s6e11"):
        if not os.path.exists(D + c + ".private.json"): print(c, "private ranking missing"); continue
        a, b, ra, rb, na, nb = load(c); n = len(a); fell = rb > ra
        print(f"\n== {c}: {n} teams on both ({na} public, {nb} private) | fell {fell.sum()} ({fell.mean():.0%}), by more than 100 places {(rb - ra > 100).sum()} ({(rb - ra > 100).mean():.0%}), by more than 500 {(rb - ra > 500).sum()} ({(rb - ra > 500).mean():.0%})")
        o = np.argsort(ra, kind="stable"); s = np.sort(a)[::-1]
        print("   public score at rank", {k: round(float(s[k - 1]), 5) for k in (1, 10, 50, 100, 200, 300, 500, 700, 1000)})
        for lo, hi in ((1, 50), (51, 100), (101, 200), (201, 300), (301, 500), (501, 700), (701, 1000)):
            q = o[lo - 1:hi]; print(f"   public {lo:>4}-{hi:<4}: private rank median {int(np.median(rb[q])):>5}, middle half {int(np.quantile(rb[q], .25)):>5} to {int(np.quantile(rb[q], .75)):<5} | fell {np.mean(rb[q] > ra[q]):4.0%} | public minus private {np.median(a[q] - b[q]):+.5f}")
