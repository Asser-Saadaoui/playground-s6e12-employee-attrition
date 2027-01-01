"""Memory of one training step in half precision, from the compiler (nothing is trained)."""
import os
os.environ.update(SMOKE="1",M="1",F16="1",OUT="smoke/enc_chk",IN="../data")
s=open("run_enc.py").read();s=s[:s.index("epoch, EPOCHS = 0, None")].replace("DATA = dict(tok=same_on_all(TOK)","SIZE[BIG]=851; START=START; V=1528\nDATA = dict(tok=same_on_all(TOK)")
exec(compile(s,"run_enc","exec"),globals())
def temp(D_,L_,H_,M_,B_,what):
    global HEADS;HEADS=H_
    p=jax.eval_shape(lambda:jax.tree.map(jnp.asarray,enc_init(np.random.default_rng(0),1528,S,D_,L_,H_)))
    if what!="fill":p={k:v for k,v in p.items() if k not in("small_w","small_b","big_w","big_b","swap_w","swap_b")};p.update(cls_w=jax.ShapeDtypeStruct((S,D_),jnp.float32),cls_b=jax.ShapeDtypeStruct((),jnp.float32))
    L=fill_loss if what=="fill" else leave_loss(B_);hp=dict(lo=.1,hi=.5,swap=.15,lam=2.) if what=="fill" else dict(noise=0.,drop=.1,soft=jnp.zeros(n+m))
    g=lambda p,i,k:jax.grad(lambda q:L(q,dict(tok=jnp.asarray(TOK),y=jnp.asarray(np.r_[y,np.zeros(m,np.int32)])),i,k,hp)*SCALE)(p)
    f=jax.jit(jax.vmap(g));st=lambda a:jax.ShapeDtypeStruct((M_,*a.shape),a.dtype)
    c=f.lower(jax.tree.map(st,p),jax.ShapeDtypeStruct((M_,B_),jnp.int32),jax.eval_shape(lambda:jax.random.split(jax.random.PRNGKey(0),M_))).compile().memory_analysis()
    print(f"{what:<6} width {D_} layers {L_} networks {M_} rows {B_}: {c.temp_size_in_bytes/2**30:.2f} GB of working memory",flush=True)
temp(256,6,8,1,2048,"fill");temp(256,6,8,5,512,"leave");temp(384,8,12,1,1024,"fill")
