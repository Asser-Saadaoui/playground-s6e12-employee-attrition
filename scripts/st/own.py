"""Stack of our own models only (no public prediction files). python own.py [file name to write]"""
import sys
from nets import *
own = src("ours"); print("own members in the bank:", [nk[i] for i in own], flush=True)
z = np.load(R + "seq/out_enc/encoder.npz"); en = two(z["oof"].mean(0), z["test"].mean(0)); o, t, C = small_all([R + "seq/out_t4/small_networks.npz"], R + "seq/out_t4/small_networks_by_token.npz"); q = np.load(R + "seq/out_t4/small_networks.npz"); s4 = two(q["oof"].mean(0), q["test"].mean(0))
compare({"+ small networks": s4, "+ fill-in transformer": en, "+ both": [s4, en]}, base=own)
if len(sys.argv) > 1: submission(sys.argv[1], [s4, en], base=own)
