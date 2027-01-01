from new import *
z=lambda t:np.load(R+f"st/trees_{t}.npz")["oof"]; r=two(z("raw1")); p=two(z("par1")); print("par1 fold 0 alone %.6f"%auc(z("par1"),fold==0))
compare({"raw trees":r,"raw + closeness trees":p,"both":[r,p]},inside=0)
b=[i for i in BASE if "k34" not in nk[i] and "k52" not in nk[i] and "k50" not in nk[i]]; print("without the public trees with surprise / closeness:",len(b)); compare({"raw trees":r,"raw + closeness trees":p},inside=0,base=b)
