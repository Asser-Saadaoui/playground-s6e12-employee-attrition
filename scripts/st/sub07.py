"""07: the stack of 74 plus our small networks (mean of all finished orders)."""
from nets import *
z = np.load(R + "seq/out_t4/small_networks.npz"); submission("07_clean74_small4", [two(z["oof"].mean(0), z["test"].mean(0))])
