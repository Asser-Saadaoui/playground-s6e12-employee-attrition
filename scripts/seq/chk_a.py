import os
s=open('run_small.py').read()
s=s.replace('train, test = train.head(1500), test.head(200)','train, test = train.head(1500), test.head(64)').replace('''if SMOKE:
    START_GPT["h"] = START_GPT["h"][:1]''','')
i=s.index('TOK, FIELD, START');j=s.index('# ---------- GPT-2 text of a row');k=s.index('def pretrain(seeds)')
s=s[:i]+s[j:k]+'''
o=gpt2_order(0);rows=np.arange(48);ids=pack(TABLE,CODES,np.r_[0,o],WIDE,IDS["eos"])
hp=per_chip([dict(key=np.asarray(jax.random.PRNGKey(0)),drop=np.float32(0),**IDS)]);p=on_chips(jax.tree.map(lambda a:np.asarray(a)[None,None],START_GPT))
a,b=score_rows(GSCORE,p,per_chip([dict(ids=ids)]),[rows],hp,48)
lp=gpt2_loss(jax.tree.map(jnp.asarray,START_GPT),dict(ids=jnp.asarray(ids)),jnp.arange(48),None,dict(drop=0.0,**IDS))
np.savez('smoke/chk.npz',ids=ids[:48],vocab=np.array(VOCAB),tot=a[0,0],by=b[0,0],order=o,loss=float(lp))
print('JAX side done, loss',float(lp))
'''
exec(compile(s,'chk','exec'))
