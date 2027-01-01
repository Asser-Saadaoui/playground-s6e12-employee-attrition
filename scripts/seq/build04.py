import json,sys
sys.path.insert(0,'.')
from cells_small import *
from cells_gpt2 import *
M=lambda s:dict(cell_type='markdown',metadata={},source=s.strip('\n').splitlines(True))
C=lambda s:dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s.strip('\n').splitlines(True))
core=open('core.py').read();eng=open('engine.py').read()
i=core.index('# ---------- GPT-2 text of a row');j=eng.index('# ---------- GPT-2 ----------');k=eng.index('def score_rows')
head='import traceback\nfrom concurrent.futures import ThreadPoolExecutor\nfrom pathlib import Path\nfrom sklearn.model_selection import StratifiedKFold\n'
cells=[M('''# S6E12: many networks that read an employee as a sentence

Each row becomes 39 tokens, with the label in front. A small transformer learns to write such rows. A new row is scored by comparing how likely it is with the label *Yes* and with the label *No*.

- One network reads the columns in one fixed order. Different orders make different mistakes, so the mean of many networks is much better than one.
- Every network is trained on 4 folds and scored on the 5th. No early stopping.
- The idea and the first recipe come from **jinusun** (generative field-token transformer) and **Takehiro Yasuda** (fixed column orders), both shared publicly for this competition.'''),
M('## 1. Transformer and optimizer'),C(head+core[:i]),M('## 2. Training many networks at once'),C(eng[:j]),C(eng[k:]),
M('## 3. Data and folds'),C(SETUP),M('## 4. Rows as tokens'),C(TOK),
M('''## 5. Which recipe is best? A test on one fold

| Recipe | Difference |
|---|---|
| `base` | 10 epochs on the labelled rows |
| `long` | 20 epochs |
| `every` | the label is given at every position, not only in front |
| `unknown` | also reads the rows of the hidden fold and of the test file, with a third label "unknown" |
| `semi` | also reads those rows, as a mixture: P(No) P(row given No) + P(Yes) P(row given Yes) |

What helps alone is then tested together. The hidden labels are never used. The recipe with the best mean of 16 networks is used for all folds.'''),C(ARMSRUN),
M('## 6. All five folds'),C(PROD),M('## 7. Result of the small networks'),C(END),
M('''## 8. GPT-2 reads the same rows as text

The recipe is the public one of **vedant26s** (Apache 2.0), which follows Chris Deotte and Masaya Kawamata: GPT-2 small, first trained on the 5,000 original rows, then on the training folds with the label first and one fixed column order. Here it is written in JAX, so that every chip can train its own network with its own column order.'''),C(core[i:].strip()+'\n\n\n'+eng[j:k].strip()),C(GTOK),M('## 9. First step: the original rows'),C(GPRE),M('## 10. Second step: the competition rows, many column orders'),C(GPROD),M('## 11. Both together'),C(GEND)]
nb=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python')),nbformat=4,nbformat_minor=4)
json.dump(nb,open('small.ipynb','w'),indent=1)
open('run_small.py','w').write('\n\n'.join(''.join(c['source']) for c in cells if c['cell_type']=='code'))
