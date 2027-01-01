import os,torch,json,glob,numpy as np
from transformers import GPT2LMHeadModel,AutoTokenizer
import pandas as pd,sys
F=glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--openai-community--gpt2/snapshots/*'))[0];S='smoke/'
z=np.load(S+'t1.npz');m=GPT2LMHeadModel.from_pretrained(F).eval()
with torch.no_grad():L=m(torch.tensor(z['ids'])).logits[...,:958].numpy()
print('largest difference to the original GPT-2:',np.abs(L-z['L']).max(),'| logits up to',np.abs(L).max().round(1))
t=AutoTokenizer.from_pretrained(F);J=json.load(open(S+'t1.json'));bad={k:(v,t(k,add_special_tokens=False).input_ids) for k,v in J.items() if v!=t(k,add_special_tokens=False).input_ids};print('token checks',len(J),'wrong:',bad)
