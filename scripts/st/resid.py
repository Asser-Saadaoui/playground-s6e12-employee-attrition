"""Can small trees on the raw columns correct the stack of 74? Weights and trees from 4 folds, scored on the 5th. Starts from the stack's log-odds."""
import os,sys;os.environ["OMP_NUM_THREADS"]="8"
from clean import *
import xgboost as xgb
base=SETS["+ giraffe trees"];X=np.asarray(A[:,base]);t0=time.time();d=pd.read_csv(R+"data/train.csv");F=[c for c in d.columns if c not in("id","attrition")]
Z=np.stack([(d[c] if d[c].dtype.kind in "if" else d[c].astype(str).astype("category").cat.codes).to_numpy(np.float32) for c in F],1);rounds=240
for k in [int(v) for v in sys.argv[1].split(",")]:
    a=fold!=k;w=fit_lr(X[a],y[a],.02,None);mg=X@w[:-1]+w[-1];s0=auc(mg,~a);tr=xgb.QuantileDMatrix(Z[a],y[a],base_margin=mg[a]);va=xgb.DMatrix(Z[~a],y[~a],base_margin=mg[~a])
    for depth in(1,3):
        log={};xgb.train(dict(objective="binary:logistic",eval_metric="auc",tree_method="hist",nthread=8,max_depth=depth,learning_rate=.02,subsample=.8,colsample_bytree=.5,min_child_weight=300,reg_lambda=50,seed=1),tr,rounds,evals=[(va,"v")],evals_result=log,verbose_eval=False)
        c=np.array(log["v"]["auc"]);print(f"fold {k} depth {depth}: stack {s0:.6f} | gain x1e-5 after rounds",{r:round(float(c[r-1]-s0)*1e5,1) for r in(10,30,60,120,240)},f"[{time.time()-t0:.0f} s]",flush=True)
