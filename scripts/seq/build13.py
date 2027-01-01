"""GPT-2 readers only, new column orders (same recipe as s6e12-many-readers, without the small networks). -> kaggle_tpu3/"""
import json, os
from build04 import *
def sub(s, *rs):
    for a, b in rs: assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
    return s
SET = sub(SETUP, ('HOURS_SMALL = float(os.environ.get("HOURS_SMALL", "3.2"))         # the small networks may use this much of it\nORDER0 = int(os.environ.get("ORDER0", "0"))                       # number of the first column order',
                  'ORDER0 = int(os.environ.get("ORDER0", "50"))                      # number of the first column order: not used in the run before'))
TK = sub(GTOK, ("default_rng(1 + number)", "default_rng(1 + ORDER0 + number)"))
PR = sub(GPRE, ("rng = np.random.default_rng([s, 11])", "rng = np.random.default_rng([ORDER0 + s, 11])"), ("PRNGKey(5000 + s)", "PRNGKey(5000 + ORDER0 + s)"))
PD = sub(GPROD, ("default_rng([k, f, 13])", "default_rng([ORDER0 + k, f, 13])"), ("PRNGKey(7000 + 10 * k + f)", "PRNGKey(7000 + 10 * (ORDER0 + k) + f)"))
i0 = GEND.index("    if DONE.all(1).any():"); i1 = GEND.index('print(f"finished after')
EN = GEND[:i0] + "    for k in np.where(GDONE.all(1))[0]:\n        print(f\"   order {ORDER0 + k}: AUC {auc(y, standard(GOOF[k])):.6f}\")\n" + GEND[i1:]
cells = [M('''# S6E12: GPT-2 readers, new column orders

Each employee is written as a sentence with the label in front, and GPT-2 learns to write such sentences. A new row is scored by comparing how likely it is with *Yes* and with *No*. Every network reads the columns in one fixed order, and new orders make different mistakes.

The recipe is the public one of **vedant26s** (Apache 2.0), which follows Chris Deotte and Masaya Kawamata: GPT-2 small, first trained on the 5,000 original rows, then on 4 of the 5 folds. No early stopping.'''),
 M('## 1. Transformer and optimizer'), C(head + core[:i]), M('## 2. Training tools'), C(eng[:j]), C(eng[k:]), M('## 3. Data and folds'), C(SET),
 M('## 4. Rows as text'), C(core[i:].strip() + '\n\n\n' + eng[j:k].strip()), C(TK), M('## 5. First step: the original rows'), C(PR), M('## 6. Second step: the competition rows'), C(PD), M('## 7. Result'), C(EN)]
nb["cells"] = cells
os.makedirs("kaggle_tpu3", exist_ok=True); slug = "s6e12-gpt2-new-orders-tpu"
json.dump(nb, open(f"kaggle_tpu3/{slug}.ipynb", "w"), indent=1)
meta = json.load(open("kaggle_small/kernel-metadata.json")); meta.update(id="assersaadaoui/" + slug, title="S6E12 GPT2 new orders TPU", code_file=slug + ".ipynb"); json.dump(meta, open("kaggle_tpu3/kernel-metadata.json", "w"), indent=1)
open("run_orders.py", "w").write("\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code"))
