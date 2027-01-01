"""Half precision with loss scaling against full precision: same networks, same rows, 60 steps. The losses must agree."""
import sys,os
s=open('run_t4.py').read().replace('train, test = train.head(1500), test.head(200)','train, test = train.head(6000), test.head(200)').replace('epochs = 1 if SMOKE else a["epochs"]','epochs = 6').replace('(32, 1, 128, 2e-3, 0.01) if SMOKE','(64, 2, 256, 2e-3, 0.01) if SMOKE')
i=s.index('TEST_FOLD, table, kept');s=s[:i]
exec(compile(s,'t4','exec'))
_,v,_=run_round('base',[(0,900),(0,901)][:ND],'base');r=np.where(FOLD==0)[0];print('RESULT',DT.__name__,[round(auc(y[r],v[0].reshape(ND,-1)[c][:len(r)]),4) for c in range(ND)])
