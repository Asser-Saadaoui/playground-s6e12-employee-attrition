import sys,re
s=open('run_small.py').read()
s=s.replace('train, test = train.head(1500), test.head(200)','train, test = train.head(75000), test.head(2000)').replace('(32, 1, 128, 2e-3, 0.01) if SMOKE','(96, 2, 256, 2e-3, 0.01) if SMOKE').replace('epochs = 1 if SMOKE else a["epochs"]','epochs = 4 if SMOKE else a["epochs"]')
i=s.index('TEST_FOLD, table, kept')
s=s[:i]+'''
arm=sys.argv[1];rows=np.where(FOLD==0)[0]
_,val,_=run_round(arm,[(0,900)]*ND,arm)
g=val[0].reshape(ND,-1)[0][:len(rows)];print('RESULT',arm,'AUC on',len(rows),'hidden rows:',round(auc(y[rows],g),5),clock())
'''
exec(compile(s,'learn','exec'))
