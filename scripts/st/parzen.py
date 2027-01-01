"""How close is a row to the 5,000 original rows, and to which of them (Yes or No)? Uses only the original file's labels. Saved for all 1,000,000 rows."""
import os; os.environ["OMP_NUM_THREADS"] = "1"
from fast import *
from concurrent.futures import ThreadPoolExecutor
t0 = time.time(); rd = lambda f: pd.read_csv(R + f); tr, te, og = rd("data/train.csv"), rd("data/test.csv"), rd("original/employee_attrition_hr_2026.csv")
F = [c for c in te.columns if c != "id"]; al = pd.concat([tr[F], te[F], og[F]], ignore_index=True); yo = (og.attrition == "Yes").to_numpy()
num = [c for c in F if al[c].dtype.kind in "if" and al[c].nunique() > 5]; cat = [c for c in F if c not in num]
Z = [((al[c] - al[c].mean()) / al[c].std()).to_numpy(np.float32)[:, None] for c in num] + [pd.get_dummies(al[c].astype(str)).to_numpy(np.float32) / np.float32(np.sqrt(2)) for c in cat]
own = [c for c in num] + [c for c, z in zip(cat, Z[len(num):]) for _ in range(z.shape[1])]; Z = np.hstack(Z); N = n + m
# two metrics: every column equal, and columns weighted by their own signal in the 5,000 original rows (absolute correlation with the label)
c0 = np.abs(np.corrcoef(np.c_[Z[N:], yo].T)[-1, :-1]); wt = np.array([c0[[i for i, o in enumerate(own) if o == c]].max() for c in own]); out, names = [], []
for tag, w in (("all", np.ones(len(own))), ("signal", np.sqrt(wt / wt.mean()))):
    A = (Z[:N] * w.astype(np.float32)); O = (Z[N:] * w.astype(np.float32)); o2 = (O ** 2).sum(1); H = [.6, 1., 1.6, 2.5] if tag == "all" else [.4, .7, 1.1, 1.8]
    D = np.empty((N, 2 * len(H) + 6), np.float32)
    def work(i):
        a = A[i:i + 2500]; d = np.maximum((a ** 2).sum(1)[:, None] + o2 - 2 * a @ O.T, 0); f = []
        for h in H:
            k = d * np.float32(-1 / (2 * h * h)); mx = k.max(1, keepdims=True); k -= mx; np.exp(k, out=k); p1, p0 = k @ yo.astype(np.float32), k @ (~yo).astype(np.float32); f += [np.log((p1 + 1e-4 * (p0 + p1) + 1e-30) / (p0 + 1e-4 * (p0 + p1) + 1e-30)), np.log(p0 + p1) + mx[:, 0]]
        q = np.argpartition(d, 100, 1)[:, :100]; dq = np.take_along_axis(d, q, 1); r = np.argsort(dq, 1); q = np.take_along_axis(q, r, 1); lab = yo[q].astype(np.float32); f += [np.sqrt(np.take_along_axis(dq, r[:, :1], 1))[:, 0], lab[:, 0], lab[:, :10].mean(1), lab[:, :30].mean(1), lab.mean(1), np.sqrt(d[:, yo].min(1)) - np.sqrt(d[:, ~yo].min(1))]
        D[i:i + 2500] = np.stack(f, 1)
    with ThreadPoolExecutor(8) as ex: list(ex.map(work, range(0, N, 2500)))
    out.append(D); names += [f"{tag}:{x}" for h in H for x in (f"ratio{h}", f"density{h}")] + [f"{tag}:{x}" for x in ("nearest", "lab1", "lab10", "lab30", "lab100", "gap")]
    print(tag, "%.0f s" % (time.time() - t0), {x: round(auc(D[:n, i]), 4) for i, x in enumerate([v for v in names if v.startswith(tag)])}, flush=True)
np.save(R + "st/parzen.npy", np.hstack(out)); json.dump(names, open(R + "st/parzen.json", "w")); print("saved", np.hstack(out).shape)
