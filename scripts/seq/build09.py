"""One TPU session: (1) the fill-in transformer, larger and with 8 networks, (2) GPT-2 in the exact text format of the generator. Two separate programs, so a problem in one does not stop the other."""
import json,os,subprocess
subprocess.run(['python3','build07.py'],check=True);subprocess.run(['python3','build08.py'],check=True)
M=lambda s:dict(cell_type='markdown',metadata={},source=s.strip('\n').splitlines(True))
C=lambda s:dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s.strip('\n').splitlines(True))
enc,full=open('run_enc.py').read(),open('run_full.py').read()
cells=[M('''# S6E12: two kinds of networks on one TPU

1. **A transformer that first learns to fill in hidden values** on train and test, without labels, and then learns the attrition label. Idea: Fritz Cremer (S6E10, 9th place), Altan Sener (S6E11, 2nd place), Subodh Dahal (S6E12).
2. **GPT-2 in the text format of the program that made the data.** It first copies the 5,000 original rows, then learns the competition rows, with the label in front. Idea: Chris Deotte (S6E10, 1st place) and vedant26s (S6E12).

Every network is trained on 4 folds and scored on the 5th. The leaderboard is not used for any choice.'''),
M('## 1. The fill-in transformer'),C('%%writefile enc.py\n'+enc),C('!PRE=2.2 LAST=3.8 python -u enc.py'),M('## 2. GPT-2 with the full text'),C('%%writefile full.py\n'+full),C('!HOURS=4.4 python -u full.py'),C('!rm -f enc.py full.py; ls -la')]
os.makedirs('kaggle_tpu2',exist_ok=True)
json.dump(dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python')),nbformat=4,nbformat_minor=4),open('kaggle_tpu2/s6e12-fill-in-and-gpt2-tpu.ipynb','w'),indent=1)
json.dump(dict(id='assersaadaoui/s6e12-fill-in-and-gpt2-tpu',title='S6E12 fill in and GPT2 TPU',code_file='s6e12-fill-in-and-gpt2-tpu.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=False,enable_tpu=True,enable_internet=True,dataset_sources=['uditjain13/employee-attrition-and-hr-analytics-2026','steubk/gpt2-openai'],competition_sources=['playground-series-s6e12'],kernel_sources=[],model_sources=[]),open('kaggle_tpu2/kernel-metadata.json','w'),indent=1)
