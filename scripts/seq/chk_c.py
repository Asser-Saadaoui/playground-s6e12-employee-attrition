"""Part 1 (JAX): text, tokens and log-probabilities of a few rows with the real 12-layer GPT-2, written to a file. Part 2 (PyTorch): the same with the official model."""
import sys,os,glob
if sys.argv[1]=='jax':
    os.environ.update(SMOKE='1',OUT='smoke/full',IN='../data:../original:'+glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--openai-community--gpt2/snapshots/*/'))[0],GPT='snapshots')
    s=open('run_full.py').read();i=s.index('COPY_EPOCHS = ');s=s[:i].replace('layers = 1 if SMOKE else 1 +','layers = 1 +');exec(compile(s,'full','exec'))
    p=jax.tree.map(jnp.asarray,start_weights());D=jax.tree.map(jnp.asarray,dict(codes=CODES,known=KNOWN_ALL,**TABLES));hp=jax.tree.map(jnp.asarray,settings(3))
    c=jnp.asarray(CODES[:4].astype(np.int32));o=reading(hp,jax.random.uniform(jax.random.PRNGKey(0),c.shape));q=jnp.take_along_axis(c,o,1)
    ids,slot,value=row_text(D,q,jnp.ones(4,bool));lp,keep=full_logp(p,ids,0.0)
    # what the scoring function must return, computed by hand from two separate texts
    sc=make_full_score();one=lambda t:jax.tree.map(lambda a:jnp.asarray(a)[None],t)
    tot,by=sc(one(p),one(dict(codes=CODES,known=KNOWN_ALL,**TABLES)),jnp.arange(4)[None],one(settings(3)),jnp.zeros(1,jnp.int32))
    u=jax.random.uniform(jax.random.fold_in(jax.random.fold_in(hp['score_key'],0),0),c.shape);o2=reading(hp,u);q2=jnp.take_along_axis(c,o2,1);hand=[]
    for lab in (NO,YES):
        a,s2,v2=row_text(D,q2.at[:,0].set(lab),jnp.ones(4,bool));l,_=full_logp(p,a,0.0);hand.append(np.asarray(jnp.where(v2[:,1:]&(s2[:,1:]>0),l,0).sum(1)))
    print('score function against the hand calculation:',np.abs(np.asarray(tot)[0][:,:2]-np.stack(hand,1)).max(),'| columns add up to the difference:',np.abs(np.asarray(by)[0].sum(1)-(hand[1]-hand[0])).max())
    np.savez('smoke/full/chk.npz',ids=np.array(VOCAB)[np.asarray(ids)],small=np.asarray(ids),lp=np.asarray(lp),keep=np.asarray(keep),vocab=np.array(VOCAB),value=np.asarray(value),slot=np.asarray(slot))
    print('row 0:',show(np.asarray(ids)[0])[:200]);print('value tokens of row 0:',[words[back[int(t)]] for t,v in zip(np.asarray(ids)[0],np.asarray(value)[0]) if v][:24])
else:
    import numpy as np,torch;from transformers import GPT2LMHeadModel
    z=np.load('smoke/full/chk.npz');net=GPT2LMHeadModel.from_pretrained(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--openai-community--gpt2/snapshots/*/'))[0]).eval()
    with torch.no_grad(): L=net(torch.tensor(z['ids'])).logits[...,torch.tensor(z['vocab'])]
    lp=L[:,:-1].log_softmax(-1).gather(-1,torch.tensor(z['small'][:,1:,None].astype('int64')))[...,0].numpy();k=z['keep'];print('largest difference per token, PyTorch against ours:',np.abs(lp-z['lp'])[k].max(),'| sum per row',(lp*k).sum(1).round(3),(z['lp']*k).sum(1).round(3))
