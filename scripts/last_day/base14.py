"""The wide table (123 + third reader + readers' mean + small networks = 125 columns) as memory maps X14.npy, Y14.npy, X14.json"""
import base13 as b, numpy as np, json; from base13 import *
r3 = two(z["oof"].astype(np.float64), np.stack([z[f"test_{k}"] for k in range(5)]).astype(np.float64).mean(0)); L = [r3, bag(), small()]
np.save(R + "last_day/X14.npy", np.hstack([np.asarray(A[:, WIDE])] + [c[0][:, None] for c in L]).astype(np.float32)); np.save(R + "last_day/Y14.npy", np.hstack([np.asarray(B[:, WIDE])] + [c[1][:, None] for c in L]).astype(np.float32)); json.dump([nk[i] for i in WIDE] + ["reader3", "gpt2_bag19", "small28"], open(R + "last_day/X14.json", "w")); print("done")
