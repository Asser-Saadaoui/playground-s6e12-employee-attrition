import re,sys,numpy as np,pandas as pd,math,json
s=open('engine.py').read();i=s.index('def small_tokens');j=s.index('def small_init');exec(s[i:j])
D='../data/'
tr=pd.read_csv(D+'train.csv',dtype=str,keep_default_na=False);te=pd.read_csv(D+'test.csv',dtype=str,keep_default_na=False);F=[c for c in te.columns if c!='id']
T,field,start,size,V=small_tokens(pd.concat([tr[F],te[F]],ignore_index=True),F)
print('tokens per row',T.shape[1],'different tokens',V);print([(F[f],int(z)) for f,z in zip(field,size)])
