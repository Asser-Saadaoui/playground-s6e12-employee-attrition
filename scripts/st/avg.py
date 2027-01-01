from new import *
X=np.asarray(A[:,BASE],np.float32); one=np.array([[auc(X[:,i],fold==k) for k in range(5)] for i in range(X.shape[1])])
def show(t,s): f=np.array([auc(s,fold==k) for k in range(5)]);print(f"{t:<44} {f.mean():.6f} {f.round(5).tolist()}",flush=True)
print("members",X.shape[1],"| best single %.6f"%one.mean(1).max(),"| weakest %.6f"%one.mean(1).min())
show("plain average of all",X.mean(1))
for q in (10,20,40): # best members chosen on the other folds
    s=np.zeros(n)
    for k in range(5):
        b=np.argsort(-one[:,[j for j in range(5) if j!=k]].mean(1))[:q];s[fold==k]=X[fold==k][:,b].mean(1)
    show(f"plain average of the best {q}",s)
print("stack (known) 0.837839")
