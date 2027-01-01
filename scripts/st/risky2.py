"""Are the changes of the fitted files spread over all test rows (then hidden rows lose), or only over a fifth of them (then they would not)? And which places do the scores mean?"""
from risky import *
import zipfile, csv, io, glob
p = pd.read_csv(R + "subs/09_clean62.csv"); ids, p = p.iloc[:, 0].to_numpy(), p.iloc[:, 1].to_numpy(float); z = lambda r: norm.ppf(rankdata(r) / (len(r) + 1)); a = z(p); M = {}
for k in ("lb_84583", "narwhal", "lb_83934", "lb_83913"):
    d = pd.read_csv(R + f"bank/fitted/{k}/submission.csv"); r = d.set_index(d.columns[0]).loc[ids].iloc[:, 0].to_numpy(float); m = z(r) - a; m -= m.mean(); M[k] = m; s = m.std()
    print(f"{k:<10} size of the moves {s:.3f} | rows moved by more than half / one / two / three times that: {np.mean(abs(m) > s / 2):.0%} / {np.mean(abs(m) > s):.0%} / {np.mean(abs(m) > 2 * s):.1%} / {np.mean(abs(m) > 3 * s):.2%}   (bell curve: 62% / 32% / 4.6% / 0.27%)")
print("a mixture with a fifth of the rows moved and the rest still would give about 13% beyond one time and 5% beyond two times"); print("moves of the two 0.845 files agree:", round(np.corrcoef(M["lb_84583"], M["narwhal"])[0, 1], 3), "| with the 0.83934 file:", round(np.corrcoef(M["lb_84583"], M["lb_83934"])[0, 1], 3))
b = places(p, p); half = np.random.default_rng(0).random(len(p)) < .5
for k in ("lb_84583", "narwhal"):
    d = pd.read_csv(R + f"bank/fitted/{k}/submission.csv"); r = d.set_index(d.columns[0]).loc[ids].iloc[:, 0].to_numpy(float); order = np.argsort(abs(M[k])); still = np.zeros(len(p), bool); still[order[:int(.8 * len(p))]] = True
    print(k, "worst case for the argument, only the 80% least moved rows are hidden: gap", round(compare(r[still], places(p[still], p[still]), p[still])[1], 1))
z_ = zipfile.ZipFile(sorted(glob.glob(R + "shakeup/now/*.zip"))[-1]); s = np.array([float(x["Score"]) for x in csv.DictReader(io.TextIOWrapper(z_.open(z_.namelist()[0]), "utf-8-sig"))])
for t, v in (("public place of a 0.84583 file", .84583), ("honest score minus 0.0066", .83888 - .0066), ("minus 0.0006", .83888 - .0006), ("minus 0.0003", .83888 - .0003)): print(f"{t}: about place {int((s > v + 1e-9).sum()) + 1} of {len(s)}")
print("teams between 0.8391 and 0.840:", int(((s > .8391 + 1e-9) & (s <= .84 + 1e-9)).sum()))
