"""Stack of 16 public models (Georgy Mamarin's bank, Apache 2.0: models by georgymamarin, goodpjw2008, chovyxu, jinusun) + our 3."""
from stack import *
N=F+[n for n in O if n.startswith('our_')];A,B=(np.column_stack([D[n] for n in N]) for D in (O,T));m,s=A.mean(0),A.std(0)
p=LogisticRegression(C=.1,solver='newton-cholesky').fit((A-m)/s,y).predict_proba((B-m)/s)[:,1]
pd.DataFrame({'id':te.id,'attrition':p}).to_csv('subs/02_public16_ours.csv',index=False);a=pd.read_csv('subs/01_stack.csv');print('rank correlation with 01:',a.attrition.corr(pd.Series(p),method='spearman'),len(p),np.isfinite(p).all())
