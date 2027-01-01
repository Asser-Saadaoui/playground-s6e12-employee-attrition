import sys;sys.path.insert(0,'.')
from core import *
import glob
F=glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--openai-community--gpt2/snapshots/*'))[0]
b=BPE(F);vocab=list(range(958));p=gpt2_params(F,vocab,{},b);ids=np.random.default_rng(0).integers(0,958,(3,90))
q=jax.tree.map(jnp.asarray,p);h=q['wte'][ids]+q['wpe'][:90];L=transformer(q,h,12)@q['wte'].T
np.savez('smoke/t1.npz',ids=ids,L=np.asarray(L))
k=jax.random.key(0);x=jnp.ones((1000,1000));d=dropout(k,x,.1);print('dropout keeps',float((d>0).mean()),'mean',float(d.mean()))
vals=[' Yes',' 3.6',' 16.0',' 6472',' 15343',' 11021',' Engineering Manager',' Non-binary',' On site',' Onsite',' Prefer not to say',' PhD',' High School',' HR',', burnout_score is',', uses_ai_tools_at_work is',' Customer Success',' R&D',' IT/Support']
json.dump({v:b(v) for v in vals},open('smoke/t1.json','w'))
