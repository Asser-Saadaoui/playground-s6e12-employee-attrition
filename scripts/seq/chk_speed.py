import os,time
t00=time.time()
os.environ.update(SMOKE="1",M="1",D="48",LAYERS="2",HEADS="4",OUT="smoke/enc_chk",IN="../data")
s=open("run_enc.py").read();s=s[:s.index("state, epoch, EPOCHS = start(), 0, None")]
exec(compile(s,"run_enc","exec"),globals())
print("setup %.0f s"%(time.time()-t00),flush=True)
B=256;P=jax.tree.map(jnp.asarray,nets[0]);data=dict(tok=jnp.asarray(TOK),y=jnp.asarray(np.r_[y,np.zeros(m,np.int32)]));h_=dict(lo=.1,hi=.5,swap=.15,lam=2.)
i=jnp.arange(B);k=jax.random.PRNGKey(0);t=jnp.asarray(TOK[:B]).astype(jnp.int32);no=jnp.zeros(t.shape,bool)
def tm(name,f,*a):
    f=jax.jit(f);q=time.time();jax.block_until_ready(f(*a));c=time.time()-q;q=time.time()
    for _ in range(5):jax.block_until_ready(f(*a))
    print(f"{name:<34} compile {c:5.1f} s | run {(time.time()-q)/5*1000:7.1f} ms",flush=True)
tm("forward",lambda p:read(p,t,no,None,0.0).sum(),P)
tm("forward + backward",jax.grad(lambda p:read(p,t,no,None,0.0).sum()),P)
hh=read(P,t,no,None,0.0)
tm("value heads, backward",jax.grad(lambda p:value_logp(p,hh,t-START).sum()),P)
tm("whole loss, backward",jax.grad(lambda p:fill_loss(p,data,i,k,h_)),P)
st=adam_init(P)
def one(s):
    l,g=jax.value_and_grad(lambda q:fill_loss(q,data,i,k,h_))(s["p"]);return adamw(s["p"],s["m"],s["v"],g,1.0,1e-3,wd=.01)
tm("loss + optimizer",one,st)
