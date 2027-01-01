import warnings;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd,sys,time
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as auc
from sklearn.model_selection import StratifiedKFold
t0=time.time();tr=pd.read_csv('data/train.csv',usecols=['id','attrition']);te=pd.read_csv('data/test.csv',usecols=['id']);y=(tr.attrition=='Yes').to_numpy().astype(int)
o,t=pd.read_parquet('bank/oof.parquet'),pd.read_parquet('bank/test.parquet');print(o.shape,t.shape,list(o.columns)[:4])
if 'id' in o:assert (o.id.values==tr.id.values).all() and (t.id.values==te.id.values).all()
F=pd.read_csv('bank/models.csv').column.tolist();fam=pd.read_csv('bank/models.csv').set_index('column').family
sk=np.zeros(len(y),int)
for k,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(o,y)):sk[b]=k
if 'fold' in o:print('same folds as ours:',(o.fold.values==sk).all())
O={c:o[c].to_numpy(float) for c in F};T={c:t[c].to_numpy(float) for c in F}
try:
    z=np.load('oof/01_baselines.npz')
    for n in [k[4:] for k in z.files if k.startswith('oof_')]:O['our_'+n],T['our_'+n]=z['oof_'+n],z['test_'+n]
except FileNotFoundError:pass
def stack(names,seed=7,C=.1):
    A=np.column_stack([O[n] for n in names]);A=(A-A.mean(0))/A.std(0);s=np.zeros(len(y));f=[]
    for a,b in StratifiedKFold(5,shuffle=True,random_state=seed).split(A,y):s[b]=LogisticRegression(C=C,solver='newton-cholesky').fit(A[a],y[a]).decision_function(A[b]);f.append(auc(y[b],s[b]))
    return auc(y,s),np.array(f)
if __name__=='__main__':
    ours=[n for n in O if n.startswith('our_')];tab=[c for c in F if 'transformer' not in fam[c]]
    for nm,L in {'10 tabular public':tab,'16 public':F,'ours':ours,'10 tabular + ours':tab+ours,'16 public + ours':F+ours}.items():
        if L:r=stack(L);R=globals().setdefault('R',{});R[nm]=r[1];print(f'{nm:20s} {r[0]:.6f} | {time.time()-t0:.0f} s',flush=True)
    if ours:print('gain from ours, per fold (x 1e-5):',((R['16 public + ours']-R['16 public'])*1e5).round(1))
