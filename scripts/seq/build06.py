"""Small networks on two T4: the same code as the TPU notebook, without GPT-2, other column orders, a shorter recipe test."""
import json,sys
sys.path.insert(0,'.')
from cells_small import *
M=lambda s:dict(cell_type='markdown',metadata={},source=s.strip('\n').splitlines(True))
C=lambda s:dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s.strip('\n').splitlines(True))
def swap(s,a,b):
    assert s.count(a)==1,(a,s.count(a)); return s.replace(a,b)
core=open('core.py').read();eng=open('engine.py').read()
i=core.index('# ---------- GPT-2 text of a row');j=eng.index('# ---------- GPT-2 ----------');k=eng.index('def score_rows')
gpu='''
import shutil, subprocess, sys

def jax_sees():
    r = subprocess.run([sys.executable, "-c", "import jax; print(jax.__version__, jax.devices()[0].platform, jax.local_device_count())"], capture_output=True, text=True)
    return r.stdout.strip().split("\\n")[-1] or r.stderr[-400:]

print("JAX sees:", jax_sees())
if shutil.which("nvidia-smi") and "gpu" not in jax_sees() and "cuda" not in jax_sees():
    print(subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "jax[cuda12]"], capture_output=True, text=True).stderr[-600:])
    print("after the installation:", jax_sees())
'''
head='import traceback\nfrom concurrent.futures import ThreadPoolExecutor\nfrom pathlib import Path\nfrom sklearn.model_selection import StratifiedKFold\n'
core_small=swap(core[:i],'DT = {"tpu"','DT = jnp.float16 if os.environ.get("F16") else {"tpu"')
setup=swap(swap(SETUP,'"3.2"','"6.6"'),'os.environ.get("ORDER0", "0")','os.environ.get("ORDER0", "200")')
tok=swap(TOK,'TRAIN, CHECKED = make_small_score(), {}, []','TRAIN, CHECKED = make_small_score(), {}, []\nfor k in ("long", "every"):\n    ARMS.pop(k)')
arms=swap(ARMSRUN,'need = 2 if SMOKE else 16','need = 2 if SMOKE else 4')
cells=[M('''# S6E12: small networks that read an employee as a sentence, on two T4

Each row becomes 39 tokens, with the label in front. A small transformer learns to write such rows. A new row is scored by comparing how likely it is with the label *Yes* and with the label *No*.

- One network reads the columns in one fixed order. The mean of many orders is much better than one network.
- Every network is trained on 4 folds and scored on the 5th. No early stopping.
- The idea and the first recipe come from **jinusun** (generative field-token transformer) and **Takehiro Yasuda** (fixed column orders), both shared publicly for this competition.'''),
M('## 1. JAX on the GPU'),C(gpu),M('## 2. Transformer and optimizer'),C(head+core_small),M('## 3. Training many networks at once'),C(eng[:j]),C(eng[k:]),
M('## 4. Data and folds'),C(setup),M('## 5. Rows as tokens'),C(tok),
M('''## 6. Which recipe is best? A test on one fold

| Recipe | Difference |
|---|---|
| `base` | the labelled rows only |
| `unknown` | also reads the rows of the hidden fold and of the test file, with a third label "unknown" |
| `semi` | also reads those rows, as a mixture: P(No) P(row given No) + P(Yes) P(row given Yes) |

The hidden labels are never used. Four networks per recipe, with the same four column orders.'''),C(arms),
M('## 7. All five folds'),C(PROD),M('## 8. Result'),C(END)]
nb=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python')),nbformat=4,nbformat_minor=4)
json.dump(nb,open('kaggle_t4/s6e12-small-readers-t4.ipynb','w'),indent=1)
json.dump({"id":"assersaadaoui/s6e12-small-readers-t4","title":"S6E12 small readers T4","code_file":"s6e12-small-readers-t4.ipynb","language":"python","kernel_type":"notebook","is_private":True,"enable_gpu":True,"enable_tpu":False,"enable_internet":True,"dataset_sources":[],"competition_sources":["playground-series-s6e12"],"kernel_sources":[],"model_sources":[]},open('kaggle_t4/kernel-metadata.json','w'),indent=1)
open('run_t4.py','w').write('\n\n'.join(''.join(c['source']) for c in cells if c['cell_type']=='code'))
