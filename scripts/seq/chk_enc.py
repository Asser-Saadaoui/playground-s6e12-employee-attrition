"""Does step 1 help? 30,000 + 10,000 rows, a small network, fold 0. Same training with labels, starting from filled-in or from random weights."""
import os
os.environ.update(SMOKE="0",D="48",LAYERS="2",HEADS="4",ROWS="256",M="2",PRE="1",LAST="9",MAX_EPOCHS=os.environ.get("ME","9"),OUT="smoke/enc_chk",IN="../data")
s=open("run_enc.py").read()
s=s.replace('train, test = text(find("train.csv", "s6e12")), text(find("test.csv", "s6e12"))','train, test = text(find("train.csv", "s6e12")).head(30000), text(find("test.csv", "s6e12")).head(10000)')
s=s.replace('assert SMOKE or PLAT != "cpu", "no TPU or GPU in this session"','').replace("speed)))","speed)) if 0 else MAX_EPOCHS)")
a=s.index("TUNE_ROWS, SCORE_ROWS, PARTS =");b=s.index("ROW = {f:");s=s[:b]
exec(compile(s,"run_enc","exec"),globals())
TUNE_ROWS=128
# what step 1 has learned: log P of a hidden value given the rest of the row, against its plain frequency
P0=jax.tree.map(lambda a:jnp.asarray(a[0,0]),FILLED);t_=jnp.asarray(TOK[:4000]).astype(jnp.int32);gain={}
f_=jax.jit(lambda j:value_logp(P0,read(P0,t_,jnp.broadcast_to(jnp.asarray(FIELD)==j,t_.shape),None,None),t_-START))
for j,c in enumerate(FEATS):
    lp=np.asarray(f_(j));q=np.where(FIELD==j)[0][0];cnt=np.bincount(TOK[:,q]-START[q]);gain[c]=round(float(lp[:,q].mean()-np.log(cnt[TOK[:4000,q]-START[q]]/len(TOK)).mean()),3)
print("### nats learned about a hidden value from the other columns:",dict(sorted(gain.items(),key=lambda v:-v[1])),flush=True)
ROW={f:np.where(FOLD==f)[0] for f in range(5)};yy=y[ROW[0]]
def go(name,ep,lrs):
    g=tune([dict(fold=0,seed=5,lr=v,drop=.1,noise=0.) for v in lrs],ep,tag=name)
    print(f"### {name:<8} {ep} epochs",{v:round(float(auc(yy,g[0,i,:len(yy)])),5) for i,v in enumerate(lrs)},f"| {clock()}",flush=True)
go("filled",4,[5e-4,2e-3])
FILLED=jax.tree.map(lambda a:np.asarray(a)[None,None],nets[0])
go("random",4,[1.5e-3,5e-3])
go("random",8,[1.5e-3,5e-3])
