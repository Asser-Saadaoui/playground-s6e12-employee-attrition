"""Would other public stacks still add something to file 18? Label-free: distance on the test rows (G) and score difference (dL) give the best weight 1/2 - dL / (2 G) and the gain weight^2 * G."""
from gate13 import *; z = np.load(D + "ext15.npz"); S, nm = z["S"].astype(np.float64), [str(k) for k in z["names"]]; a, b = np.load(D + "f17.npz"), np.load(D + "f18.npz"); t18 = b["test"]; q = 1 / (1 + np.exp(-t18)); q = q * (1 - q)
def m_(v): o = np.empty(len(v)); o[np.argsort(v, kind="stable")] = np.sort(t18); return o
pub = {"ours 15": .83899, "dhananjay": .83893, "next2060": .83886, "queyrusi": .83890, "jinusun": .83888, "sadamtorres": .83882, "mega224": .83885, "file 17": None}
g = lambda u: (q * (m_(u) - t18) ** 2).mean() / 2 * 1e5
for k, v in [*zip(nm, S), ("file 17", a["test"])]:
    G = g(v); d = pub.get(k); real = 16.4 if k == "ours 15" else 11.6 if k == "file 17" else None; dl = real if real else ((.83920 - d) * 1e5 if d else None)
    print(f"{k:<12} distance {G:5.1f} units | behind file 18 by {dl if dl is None else round(dl, 1)} (public or CV) | " + ("no estimate" if dl is None else f"best extra weight {max(0, .5 - dl / (2 * G)):.2f}, gain {max(0, .5 - dl / (2 * G)) ** 2 * G:+.2f} | if only 8 behind: {max(0, .5 - 8 / (2 * G)):.2f}, {max(0, .5 - 8 / (2 * G)) ** 2 * G:+.2f}"))
three = np.mean([m_(S[nm.index(k)]) for k in ("dhananjay", "firefox0331", "next2060")], 0); G = g(three); print("mean of the three public stacks: distance %.1f |" % G, " | ".join(f"behind by {x}: weight {max(0, .5 - x / (2 * G)):.2f}, gain {max(0, .5 - x / (2 * G)) ** 2 * G:+.2f}" for x in (4, 8, 12, 16)))
