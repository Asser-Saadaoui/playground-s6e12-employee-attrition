"""Load the network bags from Kaggle runs. Every loader returns (oof, test) on the raw log-odds scale; NaN where a fold is missing."""
from new import *
def small_bag(f, k=None):
    z = np.load(f); o, t = z["oof"], z["test"]; o, t = (o, t) if k is None else (o[k], t[k]); return o.mean(0), t.mean(0), len(o)
def gpt_bag(f):
    z = np.load(f); o, t, d = z["oof"], z["test"], z["done"]; w = d.sum(1) / d.sum(); return np.nanmean(o, 0), (t * w[:, None]).sum(0), d.sum(0)
def combine(s, temp=None, names=False):
    a = s[..., :2] + (s[..., 2:] if names else 0)
    if temp is None: return (a[..., 1] - a[..., 0]).mean(-1)
    top = a.max((-2, -1), keepdims=True); e = np.log(np.exp((a - top) / temp).mean(-2)); return e[..., 1] - e[..., 0]
def full_bag(files, **how):
    """several sets of the full-text GPT-2; a set may miss folds"""
    O, C, T, c = np.zeros(n), np.zeros(5), np.zeros(m), 0
    for f in files:
        z = np.load(f); d = z["done"]; s = combine(z["oof"], **how)
        for k in np.where(d)[0]: O[fold == k] += s[fold == k]; C[k] += 1; T += combine(z["test"][k], **how); c += 1
    return O / np.maximum(C, 1)[fold], T / c, C
def line(tag, o): print(f"{tag:<40} AUC {np.mean([auc(o, fold == k) for k in range(5)]):.6f} (mean of folds) {[round(float(auc(o, fold == k)), 5) for k in range(5)]}", flush=True)
def enc_bag(f, name=None):
    """fill-in transformer: mean over the networks of one round ('labels', 'soft') or of all"""
    z = np.load(f); q = [i for i, r in enumerate(z["round"]) if name in (None, str(r))]; return z["oof"][q].mean(0), z["test"][q].mean(0), len(q)
def small_all(files, by_token=None):
    """Mean of all small networks of several runs. An order may miss folds ('done' in the file). by_token: file of part 1; the networks that are only in its sums are added too.
    Returns oof (mean over the networks of that fold), test (mean of all single networks), networks per fold."""
    O, C = np.zeros(n), np.zeros(5); U, W = np.zeros(m), 0
    for f in files:
        z = np.load(f); o, t = z["oof"], z["test"]; d = z["done"] if "done" in z.files else np.ones((len(o), 5), bool)
        for k in range(5): O[fold == k] += o[d[:, k]][:, fold == k].sum(0); C[k] += d[:, k].sum()
        U += (t * d.sum(1)[:, None]).sum(0); W += d.sum()
    if by_token:                                                    # sums over all networks of part 1 minus the ones saved one by one
        z = np.load(by_token); q = np.load(files[0]); have = np.full(5, len(q["oof"])); every = np.array([8, 8, 8, 4, 4]); s, t = z["oof"].astype(np.float64).sum(1), z["test"].astype(np.float64).sum(1)
        c0 = np.array([(q["oof"].mean(0) - s)[fold == k].mean() if every[k] == have[k] else np.nan for k in range(5)]); c0 = np.nanmean(c0)      # constant between the saved score and the sum over tokens (log-odds of the label)
        for k in range(5):
            if every[k] > have[k]: r = fold == k; O[r] += every[k] * (s[r] + c0) - have[k] * q["oof"][:, r].mean(0); C[k] += every[k] - have[k]
        U += every.sum() * (t + c0) - have.sum() * q["test"].mean(0); W += (every - have).sum()
    return (O / C[fold]).astype(np.float32), (U / W).astype(np.float32), C.astype(int)
