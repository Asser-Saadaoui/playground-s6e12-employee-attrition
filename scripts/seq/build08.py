"""A transformer that first fills in hidden values (train + test, no labels) and then learns the label. Same code for T4 x2 and TPU."""
import json,sys,os
sys.path.insert(0,'.')
from cells_enc import *
M=lambda s:dict(cell_type='markdown',metadata={},source=s.strip('\n').splitlines(True))
C=lambda s:dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s.strip('\n').splitlines(True))
def swap(s,a,b):
    assert s.count(a)==1,(a,s.count(a)); return s.replace(a,b)
import re
core=open('core.py').read();eng=open('engine.py').read();b6=open('build06.py').read()
gpu=b6[b6.index("gpu='''")+7:];gpu=gpu[:gpu.index("'''")].replace('\\\\n','\\n')
gpu=swap(gpu,'import shutil, subprocess, sys','import os, shutil, subprocess, sys\nos.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.92")      # must be set before JAX starts')
i=core.index('# ---------- GPT-2 text of a row');t0=core.index('def transformer(');t1=core.index('def adamw(')
core_enc=swap(core[:t0]+core[t1:i],'DT = {"tpu"','DT = jnp.float16 if os.environ.get("F16") else {"tpu"')
a0=eng.index('# ---------- small networks');a1=eng.index('def small_init')
head='import traceback\nfrom pathlib import Path\nfrom sklearn.model_selection import StratifiedKFold\n'
cells=[M('''# S6E12: a transformer that first learns to fill in hidden values

**Step 1, without labels.** The network reads all rows of train and test. Some values are hidden, others are replaced by the value of another employee. It learns to guess the true values and to spot the replaced ones.

**Step 2, with labels.** The same network then trains for 4 epochs on the attrition label, once per fold.

**Step 3.** The networks of step 2 give a probability to the rows without a label (the hidden fold and the test file). New networks learn from the true labels and from these probabilities.

The labels of the hidden fold are never used for the networks that are scored on it. The leaderboard is not used for any choice.

The idea comes from three write-ups: **Fritz Cremer** (S6E10, 9th place), **Altan Sener** (S6E11, 2nd place) and **Subodh Dahal** (S6E12, "Only My Own Models").'''),
M('## 1. JAX on the GPU or TPU'),C(gpu),M('## 2. Building blocks'),C(head+core_enc),C(eng[:a0]+eng[a0:a1]),
M('## 3. The network and its two tasks'),C(NET),M('## 4. Data, folds and sizes'),C(CONF),
M('## 5. Step 1: fill in hidden values'),C(PRE),C(SURPRISE),M('''## 6. Step 2: learn the label

First a small test on fold 0: which learning rate, dropout and share of hidden values?'''),C(TUNE),M('## 7. All five folds, then the rows without labels'),C(PROD),M('## 8. Result'),C(END)]
nb=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python')),nbformat=4,nbformat_minor=4)
for kind,slug,title in(('gpu','s6e12-fill-in-transformer','S6E12 fill in transformer'),('tpu','s6e12-fill-in-transformer-tpu','S6E12 fill in transformer TPU')):
    d=f'kaggle_enc_{kind}';os.makedirs(d,exist_ok=True);json.dump(nb,open(f'{d}/{slug}.ipynb','w'),indent=1)
    json.dump(dict(id='assersaadaoui/'+slug,title=title,code_file=slug+'.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=kind=='gpu',enable_tpu=kind=='tpu',enable_internet=True,dataset_sources=[],competition_sources=['playground-series-s6e12'],kernel_sources=[],model_sources=[]),open(f'{d}/kernel-metadata.json','w'),indent=1)
open('run_enc.py','w').write('\n\n'.join(''.join(c['source']) for c in cells if c['cell_type']=='code'))
