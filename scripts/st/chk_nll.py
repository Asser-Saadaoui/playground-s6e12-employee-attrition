from new import *
z=lambda t:np.load(R+f"st/trees_{t}.npz")["oof"]; q=two(z("nll1")); r=two(z("raw1"))
compare({"raw trees":r,"raw + surprise trees":q},inside=0)
b=[i for i in BASE if not any(v in nk[i] for v in ("k34","k52","k50"))]; print("without the public trees with surprise / closeness:",len(b)); compare({"raw + surprise trees":q},inside=0,base=b)
