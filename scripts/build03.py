import json
M=lambda s:dict(cell_type='markdown',metadata={},source=s.splitlines(True));C=lambda s:dict(cell_type='code',metadata={},source=s.splitlines(True),outputs=[],execution_count=None)
W='''"""One GPU, one column order, one fold: fine-tune GPT-2 on rows written as text, score by log P(row | Yes) - log P(row | No)."""
import json, os, sys, time
import numpy as np, torch
import torch.nn.functional as F
from transformers import GPT2Config, GPT2LMHeadModel, logging
from sklearn.metrics import roc_auc_score as auc
logging.set_verbosity_error()
CFG = json.load(open(sys.argv[1]))
name, k, T0 = CFG["name"], CFG["fold"], time.time()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(CFG["seed"]); rng = np.random.default_rng(CFG["seed"])
z = np.load(CFG["data"]); X, L, XT, LT, y, fold, used, yes, no = (z[c] for c in ("X", "L", "XT", "LT", "y", "fold", "used", "yes", "no"))
say = lambda *a: print(f"{(time.time() - T0) / 60:6.1f} min | {name} fold {k} |", *a, flush=True)

if CFG["tiny"]:
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(used), n_embd=32, n_layer=1, n_head=2, n_positions=256))
else:
    model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", attn_implementation="sdpa")
    small = torch.nn.Embedding.from_pretrained(model.transformer.wte.weight[torch.from_numpy(used)].clone(), freeze=False)   # only the word pieces in the data
    model.transformer.wte, model.config.vocab_size = small, len(used)
    model.lm_head = torch.nn.Linear(small.embedding_dim, len(used), bias=False)
    model.lm_head.weight = small.weight
model = model.float().to(DEV)

def token_loss(x, n):
    """Loss of every value token (the label itself is given, not predicted). Padding counts zero."""
    x = x[:, : int(n.max())]
    with torch.autocast(DEV, torch.float16, enabled=DEV == "cuda"):
        out = model(input_ids=x[:, :-1], use_cache=False).logits
    loss = F.cross_entropy(out.float().flatten(0, 1), x[:, 1:].flatten(), reduction="none").view(len(x), -1)
    return loss * (torch.arange(1, x.shape[1], device=DEV)[None] < n[:, None])

def score(A, N, rows):
    model.eval(); s = np.zeros(len(rows), np.float32); order = np.argsort(N[rows], kind="stable")
    with torch.no_grad():
        for i in range(0, len(rows), 1024):
            o = order[i:i + 1024]; r = rows[o]
            x, n = torch.from_numpy(A[r].astype(np.int64)).to(DEV), torch.from_numpy(N[r].astype(np.int64)).to(DEV)
            v = []
            for lab in (yes, no):
                x[:, 0] = int(lab); v.append(-token_loss(x, n).sum(1))
            s[o] = (v[0] - v[1]).cpu().numpy()
    model.train(); return s

fit, val = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
probe = np.random.default_rng(0).choice(val, min(20_000, len(val)), replace=False)
B, dec = CFG["batch"], [p for p in model.parameters() if p.ndim > 1]
opt = torch.optim.AdamW([{"params": dec, "weight_decay": 0.01}, {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0}], lr=CFG["lr"], betas=(0.9, 0.99))
scaler = torch.amp.GradScaler(DEV, enabled=DEV == "cuda")

def step(rows, lr):
    for g in opt.param_groups: g["lr"] = lr
    x, n = torch.from_numpy(X[rows].astype(np.int64)).to(DEV), torch.from_numpy(L[rows].astype(np.int64)).to(DEV)
    loss = token_loss(x, n).sum() / (n - 1).sum()
    scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
    return loss.detach()

per_epoch, done, epochs, run, t1 = len(fit) // B, 0, CFG["epochs"], [], None
total = per_epoch * epochs
for e in range(CFG["epochs"]):
    if e >= epochs: break
    order = rng.permutation(fit)
    for i in range(per_epoch):
        warm = min(1.0, (done + 1) / CFG["warmup"])
        run.append(step(order[i * B:(i + 1) * B], CFG["lr"] * warm * 0.5 * (1 + np.cos(np.pi * min(1, done / total)))))
        done += 1
        if done == 50: float(run[-1]); t1 = time.time()
        if done == 350:                                    # measure the speed, then fit the number of epochs to the time budget
            float(run[-1]); speed = 300 / (time.time() - t1)
            epochs = max(1, min(CFG["epochs"], int(CFG["budget_min"] * 60 * speed / per_epoch))); total = per_epoch * epochs
            say(f"{speed * B:.0f} rows per second | {per_epoch / speed / 60:.1f} min per epoch | {epochs} epochs")
        if done % 2000 == 0: say(f"step {done:,} of {total:,} | loss {torch.stack(run[-500:]).mean():.4f}")
    p = score(X, L, probe)
    say(f"epoch {e + 1} | loss {torch.stack(run[-per_epoch // 4:]).mean():.4f} | AUC on {len(probe):,} rows of the fold {auc(y[probe], p):.5f}")
t = time.time(); o = score(X, L, val); q = score(XT, LT, np.arange(len(XT)))
np.savez_compressed(CFG["out"], rows=val, oof=o, test=q)
say(f"fold AUC {auc(y[val], o):.5f} | scoring took {(time.time() - t) / 60:.1f} min | saved")
'''
cells=[M('''# S6E12 · GPT-2 on rows written as text · one-fold test
Each employee is written as the label followed by the 27 values in a fixed order. GPT-2 learns how rows of leavers and stayers are written; a new row is scored by log P(row | Yes) − log P(row | No). Idea: Chris Deotte (S6E10), used in S6E12 by Masaya Kawamata and vedant26s.

This run: fold 0, two other column orders, one per GPU. It measures the time and the AUC before running all folds.'''),
C('''import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, transformers
from sklearn.model_selection import StratifiedKFold
from transformers import AutoTokenizer

SMOKE = bool(os.environ.get("SMOKE"))
START = time.time()
DATA  = next(Path(r) for base in ("/kaggle/input", "data") for r, _, f in os.walk(base, followlinks=True) if "train.csv" in f and "sample_submission.csv" in f)
OUT   = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("smoke")
WORK  = Path("/tmp/gpt2_rows"); WORK.mkdir(exist_ok=True)
train, test = pd.read_csv(DATA / "train.csv"), pd.read_csv(DATA / "test.csv")
y = (train["attrition"] == "Yes").to_numpy().astype(int)
fold = np.zeros(len(y), int)
for k, (_, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
    fold[b] = k
if SMOKE:
    train, test, y, fold = train.head(3000), test.head(500), y[:3000], fold[:3000]
print("torch", torch.__version__, "| transformers", transformers.__version__, "| GPUs", torch.cuda.device_count(), "|", train.shape, test.shape)'''),
M('''## 1 · Rows as text
`drivers_last`: from the weakest column to the strongest, so the strong ones are read knowing all the others. `mixed`: a fixed random order.'''),
C('''DRIVERS = ["engagement_score", "burnout_score", "manager_support_score", "work_life_balance_score", "overtime_hours_per_week", "performance_rating",
           "salary_hike_pct", "years_since_promotion", "perceived_ai_job_risk", "work_mode", "commute_minutes", "last_review_score", "monthly_income",
           "years_at_company", "job_level", "total_working_years", "age", "num_prior_companies", "job_role", "training_hours", "stock_option_level",
           "business_travel_days_per_year", "department", "marital_status", "education_level", "gender", "uses_ai_tools_at_work"]
assert sorted(DRIVERS) == sorted(c for c in test if c != "id")
ORDERS = {"drivers_last": DRIVERS[::-1], "mixed": list(np.random.default_rng(12).permutation(DRIVERS))}
tok = AutoTokenizer.from_pretrained("openai-community/gpt2")

def encode(order):
    """Token ids of all rows: label, then the values, padded on the right."""
    both, parts = pd.concat([train[order], test[order]], ignore_index=True), []
    for c in order:
        codes, values = pd.factorize(both[c])
        ids = [tok(" " + str(v))["input_ids"] for v in values]
        table = np.full((len(ids), max(map(len, ids))), -1, np.int32)
        for i, v in enumerate(ids):
            table[i, :len(v)] = v
        parts.append(table[codes])
    yes, no = tok(" Yes")["input_ids"][0], tok(" No")["input_ids"][0]
    A = np.column_stack([np.r_[np.where(y == 1, yes, no), np.full(len(test), no)].astype(np.int32), *parts])
    A = np.take_along_axis(A, np.argsort(A < 0, axis=1, kind="stable"), axis=1)      # gaps to the end
    n = (A >= 0).sum(1); A = A[:, :n.max()]
    used = np.unique(np.r_[A[A >= 0], yes, no])
    X = np.where(A >= 0, np.searchsorted(used, np.maximum(A, used[0])), 0).astype(np.int16)
    m = len(train)
    return dict(X=X[:m], L=n[:m].astype(np.int16), XT=X[m:], LT=n[m:].astype(np.int16), y=y, fold=fold, used=used.astype(np.int64),
                yes=np.searchsorted(used, yes), no=np.searchsorted(used, no))

for name, order in ORDERS.items():
    d = encode(order); np.savez(WORK / f"{name}.npz", **d)
    print(name, "| tokens per row: mean", d["L"].mean().round(1), "max", d["L"].max(), "| word pieces used", len(d["used"]))
    print("  ", tok.decode(d["used"][d["X"][0][:d["L"][0]]]))'''),
M('## 2 · Training, one process per GPU'),
C('WORKER = '+"r'''"+W.replace("'''","\"\"\"")+"'''\n"+'(WORK / "worker.py").write_text(WORKER)\nprint("worker written")'),
C('''jobs = []
for g, name in enumerate(ORDERS):
    cfg = dict(name=name, fold=0, seed=1 + g, data=str(WORK / f"{name}.npz"), out=str(OUT / f"{name}_f0.npz"), tiny=SMOKE, batch=64 if SMOKE else 128,
               lr=2e-4, warmup=20 if SMOKE else 500, epochs=2 if SMOKE else 4, budget_min=100)
    json.dump(cfg, open(WORK / f"{name}.json", "w"))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2")
    jobs.append(subprocess.Popen([sys.executable, "-u", str(WORK / "worker.py"), str(WORK / f"{name}.json")], env=env,
                                 stdout=open(WORK / f"{name}.log", "w"), stderr=subprocess.STDOUT))
seen = dict.fromkeys(ORDERS, 0)
while True:
    alive = any(j.poll() is None for j in jobs)
    for name in ORDERS:
        t = (WORK / f"{name}.log").read_text(); print(t[seen[name]:], end="", flush=True); seen[name] = len(t)
    if not alive: break
    time.sleep(5)
print("exit codes", [j.returncode for j in jobs], f"| {(time.time() - START) / 60:.0f} min")
assert not any(j.returncode for j in jobs)''')]
json.dump(dict(cells=cells,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),nbformat=4,nbformat_minor=4),open('gpt2_test/s6e12-gpt2-one-fold.ipynb','w'),indent=1)
m=dict(language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,dataset_sources=[],model_sources=[],machine_shape='NvidiaTeslaT4');m.update(id='assersaadaoui/s6e12-gpt2-one-fold-test',title='S6E12 GPT2 one fold test',code_file='s6e12-gpt2-one-fold.ipynb',kernel_sources=[],competition_sources=['playground-series-s6e12']);json.dump(m,open('gpt2_test/kernel-metadata.json','w'),indent=1)
import os;os.makedirs('smoke',exist_ok=True);open('smoke/run03.py','w').write('\n\n'.join(''.join(c['source']) for c in cells if c['cell_type']=='code'))
