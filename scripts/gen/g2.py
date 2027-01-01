"""Length of one row as text: how many GPT-2 tokens in the full text and in our short form (one token per column name)?"""
import sys, os, json; sys.path.insert(0, '../seq'); import numpy as np, pandas as pd, re, glob
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"; tr = pd.read_csv(R + "data/train.csv", dtype=str, keep_default_na=False, nrows=20000)
src = open('../seq/core.py').read(); i = src.index('class BPE'); j = src.index('def gpt2_params'); ns = dict(json=json, os=os, re=re); exec(src[i:j], ns); bpe = ns['BPE'](glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--openai-community--gpt2/snapshots/*/'))[0])
cols = ["attrition"] + [c for c in tr.columns if c not in ("id", "attrition")]; name = {c: len(bpe(f", {c} is")) for c in cols}; val = {c: {v: len(bpe(" " + v)) for v in tr[c].unique()} for c in cols}
v = sum(tr[c].map(val[c]) for c in cols); full = v + sum(name.values()); short = v + len(cols)
for t, s in (("full text", full), ("short form", short)): print(t, "tokens per row: mean %.0f, longest %d" % (s.mean(), s.max()))
print("name tokens per column:", name); print("ends of the income:", {v: bpe.word(" " + v) and len(bpe(" " + v)) for v in ("5429", "12873", "9085")})
