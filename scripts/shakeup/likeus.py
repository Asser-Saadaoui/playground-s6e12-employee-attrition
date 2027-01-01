"""Teams in our position in earlier competitions: how many teams above them fell below them, and how many passed them from below."""
from drop import *
import zipfile, csv, io, glob
z = zipfile.ZipFile(sorted(glob.glob(os.path.dirname(os.path.abspath(__file__)) + "/now/*.zip"))[-1]); now = np.sort([float(r["Score"]) for r in csv.DictReader(io.TextIOWrapper(z.open(z.namelist()[0]), "utf-8-sig"))])[::-1]
N, us = len(now), 0.83888; rank = int((now > us + 1e-9).sum() + 1); K = int((now > .8400 + 1e-9).sum())
print(f"S6E12 now: {N} teams, we are {rank}, {K} teams above 0.840 ({K / N:.1%}), {int((now > .8395 + 1e-9).sum())} above 0.8395")
for loss in (.0013, .0022, .004, .006): print(f"   an honest file like ours minus {loss}: about place {int((now > us - loss + 1e-9).sum() + 1)} on the current public ranking")
print("   scores at rank", {k: round(float(now[k - 1]), 5) for k in (100, 200, 210, 220, 230, 250, 300, 400, 500, 700, 1000, 1500)})
def cluster(a):
    """size of the group above the widest empty stretch of the public ranking (looked for between places 100 and 900; empty = widest gap over 25 places)"""
    s = np.sort(a)[::-1]; w = 25; g = s[100:900] - s[100 + w:900 + w]; return 100 + int(g.argmax()) + w // 2
for c in ("s6e6", "s6e7", "s6e8", "s6e9", "s6e10", "s6e11"):
    a, b, ra, rb, *_ = load(c); n = len(a); k = cluster(a); s = np.sort(a)[::-1]; top = np.argsort(ra, kind="stable")[:k]
    pos = [("same share of the ranking", rank / N * n), ("same distance below the group", k + (rank - K) * n / N)]
    print(f"\n== {c}: {n} teams | group at the top: {k} teams ({k / n:.0%}), public {s[k - 1]:.5f} and higher; score 100 places below it {s[k + 99]:.5f}")
    print(f"   group: {np.mean(rb[top] > ra[top]):.0%} fell, typical private place {int(np.median(rb[top]))} (middle half {int(np.quantile(rb[top], .25))} to {int(np.quantile(rb[top], .75))})")
    for name, p in pos:
        q = np.flatnonzero(np.abs(ra - p) <= .025 * n); down = np.array([((ra < ra[i]) & (rb > rb[i])).sum() for i in q]); up = np.array([((ra > ra[i]) & (rb < rb[i])).sum() for i in q]); g = np.array([(rb[top] > rb[i]).sum() for i in q])
        print(f"   {name:<30} public ~{int(p):>4} ({len(q)} teams): private {int(np.median(rb[q])):>4} (middle half {int(np.quantile(rb[q], .25))} to {int(np.quantile(rb[q], .75))}) | above them fell below: {int(np.median(down))} = {np.median(down) / p:.0%} of those above | came from below: {int(np.median(up))} | of the top group: {int(np.median(g))} of {k} ({np.median(g) / k:.0%})")
