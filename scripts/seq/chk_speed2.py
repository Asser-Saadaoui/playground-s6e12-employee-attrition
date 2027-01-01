import os,time
s=open("chk_speed.py").read();s=s[:s.index("B=256;P=")];exec(compile(s,"a","exec"),globals())
B=256;state=start();rng=np.random.default_rng(0)
for steps in (10,10,20,40):
    b=rng.integers(0,n+m,(ND,1,steps,B)).astype(np.int32);q=time.time();state,l=fill(state,DATA,b,np.full((ND,1,steps),1e-3,np.float32),hp);l=np.asarray(l);print(f"pmap(vmap(scan)) {steps} steps: {(time.time()-q):.1f} s, {(time.time()-q)/steps*1000:.0f} ms per step | loss {l.mean():.3f}",flush=True)
