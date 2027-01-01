"""Small networks, part 2: the recipe that won on fold 0 (labelled rows only, 10 epochs), new column orders, no recipe test. Unfinished orders are saved too."""
import json,os,sys
src=open('build06.py').read();ns={}
exec(src[:src.index("nb=dict(cells=cells")],ns);cells,M,C,swap=ns['cells'],ns['M'],ns['C'],ns['swap']
text=lambda c:''.join(c['source'])
at=lambda s:next(i for i,c in enumerate(cells) if s in text(c))
def change(s,*pairs):
    i=at(s);t=text(cells[i])
    for a,b in pairs:t=swap(t,a,b)
    cells[i]=C(t)
cells[0]=M('''# S6E12: small networks that read an employee as a sentence, part 2

Same networks as in part 1, with new column orders. Each row becomes 39 tokens, with the label in front. A small transformer learns to write such rows. A new row is scored by comparing how likely it is with the label *Yes* and with the label *No*.

- **What part 1 showed:** the mean of 4 orders reaches 0.83713, one network alone 0.83612. Reading the unlabelled rows as well did not help (fold 0, 4 networks each: 0.83723 without, 0.83718 and 0.83710 with them), so this run uses the labelled rows only.
- Every network is trained on 4 folds and scored on the 5th. No early stopping.
- The idea and the first recipe come from **jinusun** (generative field-token transformer) and **Takehiro Yasuda** (fixed column orders), both shared publicly for this competition.''')
change('HOURS_SMALL = ',('"6.6"','"5.5"'),('os.environ.get("ORDER0", "200")','os.environ.get("ORDER0", "204")'))
i=at('def test_recipe(arm)');del cells[i-1:i+1]
change('BEST = os.environ.get("ARM")',
 ('scores = {r["recipe"]: r["mean_of_all"] for r in table}\nBEST = os.environ.get("ARM") or max(scores, key=scores.get)\nprint("recipe used for all folds:", BEST, {k: round(v, 6) for k, v in scores.items()})','BEST = "base"                                                      # chosen in part 1'),
 ('GROUPS = 1 if SMOKE else int(os.environ.get("GROUPS", "0")) or 80 // M\nblocks = [(f, [ORDER0 + g * M + i for i in range(M)]) for g in range(GROUPS) for f in range(5)]','GROUPS = 2 if SMOKE else int(os.environ.get("GROUPS", "3"))\nblocks = [(f, [ORDER0 + g * M + i for i in range(M)]) for g in range(GROUPS) for f in ((3, 4) if g == 0 else range(5))]   # folds 0 to 2 of the first four orders were trained in part 1'),
 ('    if full.any():\n        print(','    save()\n    if full.any():\n        print('),
 ('mean of all {auc(y, OOF[full].mean(0)):.6f}", flush=True)\n        save()','mean of all {auc(y, OOF[full].mean(0)):.6f}", flush=True)'),
 ('''    full = DONE.all(1)
    np.savez(OUT / "small_networks.npz", oof=OOF[full], test=TST[full] / 5, order=np.where(full)[0] + ORDER0, recipe=BEST)''','''    some = DONE.any(1)                                             # an unfinished order has NaN in the missing folds
    np.savez(OUT / "small_networks.npz", oof=OOF[some], test=TST[some] / DONE[some].sum(1, dtype=np.float32)[:, None], done=DONE[some], order=np.where(some)[0] + ORDER0, recipe=BEST)'''))
for c in cells:
    if c['cell_type']=='markdown':
        for a,b in (('## 7. All five folds','## 6. All five folds'),('## 8. Result','## 7. Result')):
            if text(c).startswith(a):c['source']=[b]
nb=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python')),nbformat=4,nbformat_minor=4)
os.makedirs('kaggle_t4b',exist_ok=True)
json.dump(nb,open('kaggle_t4b/s6e12-small-readers-t4-part-2.ipynb','w'),indent=1)
json.dump({"id":"assersaadaoui/s6e12-small-readers-t4-part-2","title":"S6E12 small readers T4 part 2","code_file":"s6e12-small-readers-t4-part-2.ipynb","language":"python","kernel_type":"notebook","is_private":True,"enable_gpu":True,"enable_tpu":False,"enable_internet":True,"dataset_sources":[],"competition_sources":["playground-series-s6e12"],"kernel_sources":[],"model_sources":[]},open('kaggle_t4b/kernel-metadata.json','w'),indent=1)
open('run_t4b.py','w').write('\n\n'.join(text(c) for c in cells if c['cell_type']=='code'))
