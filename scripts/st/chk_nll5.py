from new import *
z=np.load(R+"st/trees_nllA.npz"); compare({"surprise trees":two(z["oof"],z["test"])})
