"""Surprise of every value from the weights of the fill-in transformer (GPU run). No training."""
import json,os,re
src=open('build08.py').read();ns={}
exec(src[:src.index("for kind,slug,title in(")],ns);cells=ns['cells'];M,C=ns['M'],ns['C']
code=lambda s:next(c for c in cells if c['cell_type']=='code' and s in ''.join(c['source']))
LOAD='''
# the weights saved by the notebook "S6E12 fill in transformer" (step 1, trained without labels)
z = np.load(find("filled_networks.npz"))
like = enc_init(np.random.default_rng(0), V, S, D, LAYERS, HEADS)
FILLED = jax.tree_util.tree_map_with_path(lambda k, a: z[jax.tree_util.keystr(k)].astype(np.float32), like)
nets = jax.tree.leaves(FILLED)[0].shape[0]
FILLED = jax.tree.map(lambda a: a[np.arange(ND) % nets], FILLED)
print(nets, "networks,", ND, "chips |", sum(a[0].size for a in jax.tree.leaves(FILLED)), "weights each")
'''
out=[M('''# S6E12: how surprising is every value?

A transformer has learned to fill in hidden values from all rows of train and test, without labels. Here each column is hidden once and the network says how likely the true value was, and which value it expected. These columns are new inputs for boosted trees.'''),
M('## 1. Setup')]+[code('def jax_sees'),code('def layer_norm'),code('def adam_init'),code('def encoder'),code('BIGGER = PLAT')]+[M('## 2. Load the network'),C(LOAD),M('## 3. Surprise of every value'),code('def surprise(')]
os.makedirs('kaggle_sur',exist_ok=True)
json.dump(dict(cells=out,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python')),nbformat=4,nbformat_minor=4),open('kaggle_sur/s6e12-surprise-of-every-value.ipynb','w'),indent=1)
json.dump(dict(id='assersaadaoui/s6e12-surprise-of-every-value',title='S6E12 surprise of every value',code_file='s6e12-surprise-of-every-value.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,dataset_sources=[],competition_sources=['playground-series-s6e12'],kernel_sources=['assersaadaoui/s6e12-fill-in-transformer'],model_sources=[]),open('kaggle_sur/kernel-metadata.json','w'),indent=1)
open('run_sur.py','w').write('\n\n'.join(''.join(c['source']) for c in out if c['cell_type']=='code'))
