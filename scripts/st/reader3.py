"""The third GPT-2 reader (DistilGPT-2, column order reversed) and the copies of the generator on the clean 62. Rule fixed before the result: at least +1 and 4 of 5 folds on the base split.
python reader3.py reader|copies|both|write <name>"""
import sys, glob; from gate import *
O = R + "gpt2b/out/"; z = np.load(O + "distil_gpt2.npz"); full = lambda s: (np.asarray(s[:n], np.float64), np.asarray(s[n:], np.float64))
def reader():
    o = z["oof"].astype(np.float64); t = np.stack([z[f"test_{k}"] for k in range(5) if f"test_{k}" in z.files]).astype(np.float64); assert np.isfinite(o).all(), "folds are missing"
    print("reader alone: mean of folds %.6f" % np.mean([auc(o, fold == k) for k in range(5)]), "| spread test/train of one fold model %.4f" % (t.std(1).mean() / np.mean([o[fold == k].std() for k in range(5)])), "| fold models agree on test:", np.corrcoef(t).round(4)[0].tolist(), flush=True); return two(o, t.mean(0))
def copies():
    s = np.concatenate([np.load(f)["totals"] for f in sorted(glob.glob(O + "distil_copy*.npz"))]); m = s.mean(0); print(f"copies of the generator: {len(s)} readings, one reading {np.mean([auc(v[:n], np.ones(n, bool)) for v in s]):.6f}, mean of all {auc(m[:n], np.ones(n, bool)):.6f} (never saw a label)", flush=True); return two(*full(m))
if __name__ == "__main__":
    w = sys.argv[1]
    if w == "reader": gate("+ third GPT-2 reader", [reader()])
    if w == "copies": gate("+ copies of the generator", [copies()])
    if w == "both": gate("+ reader + copies", [reader(), copies()])
    if w == "write": submission(sys.argv[2], [reader()] + ([copies()] if "copies" in sys.argv[3:] else []), C=.01, base=B62)
