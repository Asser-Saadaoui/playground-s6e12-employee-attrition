import json,sys
sys.path.insert(0,'.')
from cells_full import *
M=lambda s:dict(cell_type='markdown',metadata={},source=s.strip('\n').splitlines(True))
C=lambda s:dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s.strip('\n').splitlines(True))
core=open('core.py').read();eng=open('engine.py').read();g=core.index('def gpt2_params')
part=lambda a,b:eng[eng.index(a):eng.index(b)].strip()
tools='\n\n\n'.join([part('def adam_init','def make_train'),part('def on_chips','def batches'),part('def auc','# ---------- small networks')])
head='import traceback\nfrom pathlib import Path\nfrom sklearn.model_selection import StratifiedKFold\n'
cells=[M('''# S6E12: GPT-2 that starts from a copy of the data generator

The rows of this competition look like the output of a small language model that was trained on the 5,000 original rows, with sentences such as *"age is 38, gender is Female, ..."*.

1. **Copy the generator:** GPT-2 learns the original rows in the same text format, every row in a new column order.
2. **Learn the competition rows** from that start, with the label in front. The hidden fold is never used for training.
3. **Score a row:** how likely is the text with *attrition is Yes* in front, compared with *attrition is No*?

Sources: the idea of copying the generator comes from **Chris Deotte** (1st place, Playground S6E10), the text format from the library **GReaT**.'''),
M('## 1. Transformer and optimizer'),C(head+core[:g]),C(tools),M('## 2. Data and folds'),C(FSETUP),M('## 3. Rows as sentences'),C(FTEXT),M('## 4. Training and scoring'),C(FNET),
M('## 5. A copy of the generator'),C(FCOPY),M('## 6. Speed'),C(FPLAN),M('''## 7. First round: one fixed column order or a new order for every row?

A fixed order is easier to learn and cheap to score. With random orders one network can average over many orders.'''),C(FRUN),M('## 8. The other rounds'),C(FPROD),M('## 9. Result'),C(FEND)]
nb=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python')),nbformat=4,nbformat_minor=4)
json.dump(nb,open('full.ipynb','w'),indent=1)
open('run_full.py','w').write('\n\n'.join(''.join(c['source']) for c in cells if c['cell_type']=='code'))
