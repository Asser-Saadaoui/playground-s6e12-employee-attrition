import os,torch,glob,numpy as np,pandas as pd,torch.nn.functional as nnf
from transformers import AutoTokenizer,GPT2LMHeadModel
D='../';z=np.load('smoke/chk.npz');vocab=z['vocab'].tolist();small={t:i for i,t in enumerate(vocab)}
g=glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--openai-community--gpt2/snapshots/*'))[0];tok=AutoTokenizer.from_pretrained(g);encode=lambda s:tok(s,add_special_tokens=False).input_ids
tr=pd.read_csv(D+'data/train.csv',dtype=str,keep_default_na=False,nrows=48);te=pd.read_csv(D+'data/test.csv',nrows=1);F=[c for c in te.columns if c!='id'];COLS=['attrition']+F
O=[0]+list(np.random.default_rng(1).permutation(27)+1);assert (z['order']==np.array(O[1:])).all()
rows=[];slot=[]
for i in range(48):
    a,s=[],[]
    for j in O:q=[small[100000+j]]+[small[t] for t in encode(' '+tr[COLS[j]][i])];a+=q;s+=[j]*len(q)
    rows.append(a);slot.append(s)
same=all((z['ids'][i][:len(r)]==r).all() and (z['ids'][i][len(r):]==small[50256]).all() for i,r in enumerate(rows));print('tokens identical to the public code:',same,'| lengths',min(map(len,rows)),max(map(len,rows)))
net=GPT2LMHeadModel.from_pretrained(g).eval();E=net.transformer.wte.weight.data
e=torch.stack([E[t] if t<100000 else E[torch.tensor(encode(f", {COLS[t-100000]} is"))].mean(0) for t in vocab]).clone();net.transformer.wte=torch.nn.Embedding(len(vocab),768);net.transformer.wte.weight.data.copy_(e);net.lm_head=torch.nn.Linear(768,len(vocab),bias=False);net.lm_head.weight=net.transformer.wte.weight
tot=[];by=np.zeros((48,28));nll=0;cnt=0
with torch.no_grad():
    for i,r in enumerate(rows):
        L=[]
        for lab in ('Yes','No'):
            q=list(r);q[1]=small[encode(' '+lab)[0]];x=torch.tensor([q+[small[50256]]]);lp=-nnf.cross_entropy(net(input_ids=x).logits[0,:-1],x[0,1:],reduction='none');L.append(lp)
        d=(L[0]-L[1]).numpy();s=np.array(slot[i][1:]+[-1]);keep=s!=0;tot.append(d[keep].sum())
        for k,j in enumerate(O):by[i,k]=d[(s==j)].sum() if j else 0
        x=torch.tensor([r+[small[50256]]]);nll-=-nnf.cross_entropy(net(input_ids=x).logits[0,:-1],x[0,1:],reduction='sum').item();cnt+=len(r)
tot=np.array(tot);print('score, largest difference:',np.abs(tot-z['tot']).max().round(4),'| typical size',np.abs(tot).mean().round(2),'| per column:',np.abs(by-z['by'][:,:28]).max().round(4));print('loss',round(nll/cnt,5),'JAX',float(z['loss']))
