"""Mean of two stacks: the clean 74 and a much larger one. Every fold: weights from the 4 other folds."""
from clean import *
import sys
K=list(SETS); big=[SETS[k] for k in K if k.startswith(("+ jin/gpj trees",))][0]; mid=SETS["+ giraffe networks"]; print("members",len(SETS["+ giraffe trees"]),len(mid),len(big),flush=True); t0=time.time()
def run(cols,C):
    X=np.asarray(A[:,cols]); o=np.zeros(n); w=None
    for k in range(5): a=fold!=k; w=fit_lr(X[a],y[a],C,w); z=X[~a]@w[:-1]; o[~a]=(z-z.mean())/z.std()
    return o
def nrm(v):
    from scipy.special import ndtri
    o=np.zeros(n)
    for k in range(5): q=fold==k; o[q]=ndtri((pd.Series(v[q]).rank().to_numpy()-.5)/q.sum())
    return o
ev=lambda o:np.array([auc(o,fold==k) for k in range(5)]); P={}
for tag,cols,C in [("74 C.02",SETS["+ giraffe trees"],.02),(f"{len(big)} C.02",big,.02),(f"{len(big)} C.2",big,.2),(f"{len(mid)} C.02",mid,.02)]:
    P[tag]=run(cols,C); r=ev(P[tag]); b=b if len(P)>1 else r; print(f"{tag:<12} CV {r.mean():.6f} gain {((r-b)*1e5).mean():+.1f} {((r-b)*1e5).round(1).tolist()} [{time.time()-t0:.0f} s]",flush=True)
a="74 C.02"
for o in list(P)[1:]:
    for w in (.3,.5): r=ev((1-w)*P[a]+w*P[o]); s=ev((1-w)*nrm(P[a])+w*nrm(P[o])); print(f"74 + {w} x {o:<10} CV {r.mean():.6f} gain {((r-b)*1e5).mean():+.1f} {((r-b)*1e5).round(1).tolist()} | with ranks {((s-b)*1e5).mean():+.1f}",flush=True)
