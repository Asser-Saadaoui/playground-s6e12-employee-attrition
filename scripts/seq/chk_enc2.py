import os
os.environ.update(SMOKE="1",M="1",OUT="smoke/enc_chk",IN="../data")
s=open("run_enc.py").read();s=s[:s.index("ROW = {f:")]
exec(compile(s,"run_enc","exec"),globals())
ROW={f:np.where(FOLD==f)[0] for f in range(5)}
P=jax.tree.map(lambda a:jnp.asarray(a[0,0]),{k:v for k,v in FILLED.items()})
t=jnp.asarray(TOK[:512]).astype(jnp.int32);h=read(P,t,jnp.zeros(t.shape,bool),None,None)
print("h",h.shape,"overall std %.3f"%h.std(),"| std over rows %.4f"%h.std(0).mean(),"| tok %.4f pos %.4f"%(P["tok"].std(),P["pos"].std()))
P["cls_w"]=jnp.zeros((S,D));P["cls_b"]=jnp.float32(HALF)
data=dict(tok=jnp.asarray(TOK),y=jnp.asarray(np.r_[y,np.zeros(m,np.int32)]));hp=dict(noise=0.,drop=.1,soft=jnp.zeros(n+m));L=leave_loss(128)
st=dict(p=P,m=jax.tree.map(jnp.zeros_like,P),v=jax.tree.map(jnp.zeros_like,P));rng=np.random.default_rng(0);rows=np.where(FOLD!=0)[0]
step=jax.jit(lambda p,m_,v_,i,k,t,lr:(lambda g:adamw(p,m_,v_,g,t,lr,wd=.01)+(jnp.sqrt((g["cls_w"]**2).sum()),))(jax.grad(lambda q:L(q,data,i,k,hp))(p)))
sc=jax.jit(lambda p,i:leave_logit(p,read(p,data["tok"][i].astype(jnp.int32),jnp.zeros((len(i),S),bool),None,None)))
val=jnp.asarray(ROW[0]);p,a,b=st["p"],st["m"],st["v"]
for i in range(1,301):
    p,a,b,g=step(p,a,b,jnp.asarray(rng.choice(rows,128)),jax.random.PRNGKey(i),float(i),4e-4)
    if i in(1,5,18,60,150,300):
        z=np.asarray(sc(p,val));print(i,"mean %.4f spread %.5f AUC %.4f"%(z.mean(),z.std(),auc(y[ROW[0]],z)),"| cls_w mean abs %.6f grad norm %.5f"%(np.abs(p["cls_w"]).mean(),g),flush=True)
