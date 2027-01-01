from new import *
z=lambda t:np.load(R+f"st/trees_{t}.npz")["oof"]
compare({k:two(z(k)) for k in("nll1","nll3","nll4")}|{"nll3 + nll4":[two(z("nll3")),two(z("nll4"))]},inside=0)
