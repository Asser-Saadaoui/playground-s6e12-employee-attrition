"""Builds the T4 notebook: DistilGPT-2 reads the rows in one fixed column order (the public order reversed), five folds. The copies that only know the 5,000 original rows also score all rows."""
import json, os
H = os.path.dirname(os.path.abspath(__file__)); M = lambda s: dict(cell_type="markdown", metadata={}, source=s.strip("\n").splitlines(True)); C = lambda s: dict(cell_type="code", metadata={}, source=s.strip("\n").splitlines(True), outputs=[], execution_count=None)
ROWS = '''"""Rows as GPT-2 tokens, without gaps"""
import numpy as np


def pack(code, order, table, end, wide):
    """code: rows x 28 piece numbers. order: one reading order, or one per row. Gives tokens, lengths (end token included) and the column of every token"""
    tokens, sizes, column = [], [], []
    for i in range(0, len(code), 50_000):
        c = code[i:i + 50_000]
        o = np.broadcast_to(order, c.shape) if order.ndim == 1 else order[i:i + 50_000]
        t = table[np.take_along_axis(c, o, 1)]
        s = np.broadcast_to(o[:, :, None], t.shape).reshape(len(c), -1)
        t = t.reshape(len(c), -1)
        k = (t >= 0).sum(1)
        keep = np.argsort(t < 0, axis=1, kind="stable")[:, :wide]
        t, s = np.take_along_axis(t, keep, 1), np.take_along_axis(s, keep, 1)
        gap = np.arange(wide)[None] >= k[:, None]
        t[gap], s[gap] = end, 28
        tokens.append(t.astype(np.int16)); sizes.append(k + 1); column.append(s.astype(np.int8))
    return np.concatenate(tokens), np.concatenate(sizes).astype(np.int16), np.concatenate(column)
'''
WORKER = '''"""One GPU, several jobs. First learn the 5,000 original rows, then the competition rows with the label in front."""
import json, sys, time
import numpy as np, torch
import torch.nn.functional as F
from transformers import GPT2Config, GPT2LMHeadModel, logging
from sklearn.metrics import roc_auc_score as auc
from rows import pack

logging.set_verbosity_error()
CFG, T0 = json.load(open(sys.argv[1])), time.time()
DEV, SMOKE = "cuda" if torch.cuda.is_available() else "cpu", CFG["smoke"]
z = np.load(CFG["data"])
y, fold, n = z["y"], z["fold"], len(z["y"])
gpu = lambda a: torch.from_numpy(a.astype(np.int64) if a.ndim == 1 else a).to(DEV)
TOKENS, LENGTH, COLUMN = gpu(z["X"]), gpu(z["L"]), gpu(z["S"])             # train rows, then test rows
FIRST, FIRST_LENGTH = gpu(z["X0"]), gpu(z["L0"])
VOCAB, NAME, NAMES = CFG["vocab"], CFG["name"], CFG["names"]
say = lambda *a: print(f"{(time.time() - T0) / 3600:5.2f} h | GPU {CFG['gpu']} |", *a, flush=True)


def new_model():
    torch.manual_seed(CFG["seed"])
    if SMOKE:
        return GPT2LMHeadModel(GPT2Config(vocab_size=len(VOCAB), n_embd=32, n_layer=1, n_head=2, n_positions=256)).to(DEV)
    net = GPT2LMHeadModel.from_pretrained(CFG["model"], attn_implementation="sdpa")
    old = net.transformer.wte.weight.data
    new = torch.stack([old[t] if t < NAME else old[torch.tensor(NAMES[t - NAME])].mean(0) for t in VOCAB]).clone()
    net.config.vocab_size, net.config.use_cache = len(VOCAB), False
    net.transformer.wte = torch.nn.Embedding(*new.shape)
    net.transformer.wte.weight.data.copy_(new)
    net.lm_head = torch.nn.Linear(new.shape[1], new.shape[0], bias=False)
    net.lm_head.weight = net.transformer.wte.weight
    return net.to(DEV)


def log_probs(net, ids):
    with torch.autocast(DEV, torch.float16, enabled=DEV == "cuda"):
        out = net(input_ids=ids[:, :-1]).logits
    return -F.cross_entropy(out.float().flatten(0, 1), ids[:, 1:].flatten(), reduction="none").view(len(ids), -1)


def epoch(rows, length, batch):
    """Shuffled batches of rows with similar length, so that little is spent on padding."""
    rows = rows[torch.randperm(len(rows), device=DEV)][: len(rows) // batch * batch]
    out = []
    for part in rows.split(50 * batch):
        part = part[torch.argsort(length[part])].view(-1, batch)
        out.append(part[torch.randperm(len(part), device=DEV)])
    return torch.cat(out)


def fit(net, tokens, length, batches, lr, warm, tag):
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0, fused=DEV == "cuda")
    scaler = torch.amp.GradScaler(DEV, enabled=DEV == "cuda")
    total, top, run, t = len(batches), length[batches].max(1).values.tolist(), [], time.time()
    for s, rows in enumerate(batches):
        for g in opt.param_groups:
            g["lr"] = lr * min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm)))
        ids = tokens[rows, : top[s]].long()
        ok = torch.arange(1, top[s], device=DEV)[None] < length[rows][:, None]
        loss = -(log_probs(net, ids) * ok).sum() / ok.sum()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        run.append(loss.detach())
        if s + 1 in (500, total) or (s + 1) % 5000 == 0:
            v = float(torch.stack(run[-500:]).mean())
            say(f"{tag} | step {s + 1:,} of {total:,} | loss {v:.4f} | {(s + 1) * batches.shape[1] / (time.time() - t):.0f} rows per second")


@torch.no_grad()
def score(net, tokens, length, column, rows):
    """log P(row | Yes) - log P(row | No), as a sum over the columns (1 to 27; 28 = the end token)"""
    net.eval()
    out = torch.zeros(len(rows), 29, device=DEV)
    for part in torch.argsort(length[rows]).split(512):
        r = rows[part]
        k = length[r]
        top = int(k.max())
        ids, col = tokens[r, :top].long(), column[r, 1:top].long()
        ok = torch.arange(1, top, device=DEV)[None] < k[:, None]
        for sign, label in ((1, CFG["yes"]), (-1, CFG["no"])):
            ids[:, 1] = label
            out[part] = out[part].scatter_add(1, col, sign * log_probs(net, ids) * ok)
    out[:, 0] = 0                                                  # the label token itself does not count
    return out.cpu().numpy()


def copy_of_generator(seed, batch, passes):
    """DistilGPT-2 that only knows the original rows: every pass has its own column orders"""
    CFG["seed"] = seed
    net, per = new_model(), len(FIRST) // CFG["passes"]
    order = torch.cat([epoch(torch.arange((i % CFG["passes"]) * per, (i % CFG["passes"] + 1) * per, device=DEV), FIRST_LENGTH, batch) for i in range(passes)])
    fit(net, FIRST, FIRST_LENGTH, order, 5e-5, 300, f"original rows, seed {seed}, batch {batch}")
    return {k: v.detach().clone() for k, v in net.state_dict().items()}


hours = lambda: (time.time() - T0) / 3600
copies = {CFG["gpu"]: copy_of_generator(CFG["gpu"], 16, CFG["passes"])}
net, longest = new_model(), 0.0
say(f"{sum(p.numel() for p in net.parameters()) / 1e6:.0f} million weights")
for f in CFG["jobs"]:
    if hours() + 1.03 * longest > CFG["hours"]:
        say("no time left for fold", f)
        continue
    t = time.time()
    net.load_state_dict(copies[CFG["gpu"]])
    torch.manual_seed(1000 + 10 * CFG["gpu"] + f)
    rows = gpu(np.flatnonzero(fold != f))
    fit(net, TOKENS, LENGTH, torch.cat([epoch(rows, LENGTH, 64) for _ in range(CFG["epochs"])]), 7e-5, 300, f"fold {f}")
    held = np.flatnonzero(fold == f)
    s, test = (score(net, TOKENS, LENGTH, COLUMN, gpu(r)).sum(1) for r in (held, np.arange(n, len(TOKENS))))
    np.savez(CFG["out"] + f"_fold{f}.npz", rows=held, oof=s, test=test)
    say(f"fold {f} | AUC {auc(y[held], s):.6f}")
    longest = max(longest, (time.time() - t) / 3600)

# the time that is left: the copies of the generator score all rows, each time in another column order
del TOKENS, LENGTH, COLUMN
totals, used, by_column, longest = [], [], 0.0, 0.0
for c, k in CFG["extra"]:                                          # copy number, order number
    if hours() + 1.05 * longest + (0 if c in copies else 0.7) > CFG["hours_extra"]:
        say("time is up")
        break
    if c not in copies:
        copies[c] = copy_of_generator(c, 32, CFG["passes_big"])
    t = time.time()
    net.load_state_dict(copies[c])
    X, L, S = pack(z["A"], np.r_[0, np.random.default_rng(100 + k).permutation(27) + 1], z["table"], CFG["end"], CFG["wide"])
    s = score(net, gpu(X), gpu(L), gpu(S), torch.arange(len(X), device=DEV))
    by_column = by_column + s[:, 1:28]
    totals.append(s.sum(1)); used.append((c, k))
    np.savez(CFG["out"] + f"_copy{CFG['gpu']}.npz", totals=np.stack(totals), used=np.array(used), by_column=(by_column / len(used)).astype(np.float16))
    say(f"copy {c}, order {k} | AUC on the train rows, whose labels it never saw: {auc(y, s.sum(1)[:n]):.6f} | mean of {len(used)}: {auc(y, np.mean(totals, 0)[:n]):.6f}")
    longest = max(longest, (time.time() - t) / 3600)
'''
CELL = lambda s: s.replace("@@ROWS@@", "r'''" + ROWS.replace("'''", '"""') + "'''")
cells = [M('''
# S6E12 · DistilGPT-2 reads each employee as a sentence
Each row is written as text with the answer in front: *attrition No, perceived_ai_job_risk 4, …*. The score is log P(row | Yes) − log P(row | No). Idea: Chris Deotte (1st place, S6E10). Recipe with one fixed column order: Vedant Singhal (S6E12).

What is different here: **DistilGPT-2** (half the layers, so all folds fit in one session) and **his column order reversed**, so every pair of columns is also read in the other direction.

The data was probably written by a GPT-2 that learned 5,000 original rows. The models that only know these rows (step 1) are copies of that generator: in the time that is left they score all rows too, without ever seeing a competition label (idea: URAD, 2nd place, S6E9; Subodh Dahal, S6E12).
'''), C('''
import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, transformers
from sklearn.metrics import roc_auc_score as auc
from sklearn.model_selection import StratifiedKFold
from transformers import AutoTokenizer

SMOKE, START = bool(os.environ.get("SMOKE")), time.time()
ROOT = Path("/kaggle/input") if Path("/kaggle/input").exists() else Path(os.environ.get("DATA", "."))
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(os.environ.get("OUT", "smoke"))
WORK = Path("/tmp/distil_rows")
WORK.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
find = lambda name: next(Path(r) / name for r, _, f in os.walk(ROOT, followlinks=True) if name in f)
read = lambda name: pd.read_csv(find(name), dtype=str, keep_default_na=False)          # the text exactly as written
train, test, orig = read("train.csv"), read("test.csv"), read("employee_attrition_hr_2026.csv")
if SMOKE:
    train, test, orig = train.head(3000), test.head(500), orig.head(320)
y = (train["attrition"] == "Yes").to_numpy().astype(int)
fold = np.zeros(len(y), int)
for k, (_, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
    fold[b] = k
print("torch", torch.__version__, "| transformers", transformers.__version__, "| GPUs", torch.cuda.device_count(), "|", train.shape, test.shape, orig.shape)
'''), M('''
## 1 · Rows as tokens
A column name is one new token; it starts as the mean of the GPT-2 tokens of its name. Values keep their usual GPT-2 tokens.
'''), C(CELL('''
ROWS = @@ROWS@@
tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
bpe = lambda s: tok(s, add_special_tokens=False)["input_ids"]
FEATS = [c for c in test if c != "id"]
COLS, NAME = ["attrition"] + FEATS, 100_000                       # NAME + j: the token of column j
ORDER = np.r_[0, (np.random.default_rng(1).permutation(27) + 1)[::-1]]      # the label, then the public order reversed
pieces, place = [], []
for j, c in enumerate(COLS):
    values = sorted(set(train[c]) | set(orig[c]) | (set(test[c]) if j else set()))
    place.append({v: len(pieces) + i for i, v in enumerate(values)})
    pieces += [[NAME + j] + bpe(" " + v) for v in values]
END = tok.eos_token_id
numbers = {t for x in range(1000) for s in (str(x), f" {x}") if len(bpe(s)) == 1 for t in bpe(s)}
VOCAB = sorted({END} | numbers | {t for p in pieces for t in p})
small = {t: i for i, t in enumerate(VOCAB)}
TABLE = np.full((len(pieces), max(map(len, pieces))), -1, np.int32)
for i, p in enumerate(pieces):
    TABLE[i, :len(p)] = [small[t] for t in p]
codes = lambda d: np.stack([d[c].map(place[j]).to_numpy() if c in d else np.full(len(d), place[0]["No"]) for j, c in enumerate(COLS)], 1).astype(np.int64)


(WORK / "rows.py").write_text(ROWS)
sys.path.insert(0, str(WORK))
from rows import pack

A, A0 = np.concatenate([codes(train), codes(test)]), codes(orig)
WIDE = 1 + max(int((TABLE[a[i:i + 50_000]] >= 0).sum((1, 2)).max()) for a in (A, A0) for i in range(0, len(a), 50_000))
END_ID = small[END]
X, L, S = pack(A, ORDER, TABLE, END_ID, WIDE)
PASSES, rng = 2 if SMOKE else 60, np.random.default_rng(7)
X0, L0, _ = pack(np.tile(A0, (PASSES, 1)), rng.random((PASSES * len(A0), 28)).argsort(1), TABLE, END_ID, WIDE)         # the original rows: a new order for every row and pass
np.savez(WORK / "rows.npz", X=X, L=L, S=S, X0=X0, L0=L0, y=y, fold=fold, A=A.astype(np.int32), table=TABLE)
word = lambda t: COLS[t - NAME] + "=" if t >= NAME else tok.decode([t]).strip()
print(f"{len(VOCAB):,} tokens in use | tokens per row: mean {L.mean():.1f}, max {L.max()}")
print("row 0:", " ".join(word(VOCAB[t]) for t in X[0][:30]), "...")
''')), M('''
## 2 · Training: one process per GPU
Each GPU first learns the 5,000 original rows (60 passes, columns shuffled), then its folds (5 passes, label first, fixed order). Then the copies of the generator score all rows until the time is up.
'''), C('WORKER = ' + "r'''" + WORKER.replace("'''", '"""') + "'''\n" + '(WORK / "worker.py").write_text(WORKER)\nprint("worker written")'), C('''
base = dict(data=str(WORK / "rows.npz"), out=str(OUT / "distil"), smoke=SMOKE, vocab=[int(t) for t in VOCAB], name=NAME, names=[bpe(f", {c} is") for c in COLS],
            yes=small[bpe(" Yes")[0]], no=small[bpe(" No")[0]], passes=PASSES, epochs=1 if SMOKE else 5, hours=10.4, hours_extra=10.8, model="distilbert/distilgpt2",
            passes_big=2 if SMOKE else 100, end=END_ID, wide=WIDE)
running = []
extra = [[(0, k) for k in range(6)], [(1, 10), (1, 11), (2, 20), (2, 21), (1, 12), (2, 22), (1, 13), (2, 23)]]
for g, jobs in enumerate(([0, 2, 4], [1, 3])):
    json.dump(dict(base, gpu=g, jobs=jobs, extra=extra[g][:3] if SMOKE else extra[g]), open(WORK / f"{g}.json", "w"))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2")
    running.append(subprocess.Popen([sys.executable, "-u", str(WORK / "worker.py"), str(WORK / f"{g}.json")], env=env, stdout=open(WORK / f"{g}.log", "w"), stderr=subprocess.STDOUT))
seen = [0, 0]
while True:
    alive = any(p.poll() is None for p in running)
    for g in (0, 1):
        t = (WORK / f"{g}.log").read_text(); print(t[seen[g]:], end="", flush=True); seen[g] = len(t)
    if not alive:
        break
    time.sleep(5)
print("exit codes", [p.returncode for p in running], f"| {(time.time() - START) / 3600:.2f} h")
'''), M('''
## 3 · Result
'''), C('''
oof, tests = np.full(len(y), np.nan, np.float32), {}
for f in range(5):
    p = OUT / f"distil_fold{f}.npz"
    if p.exists():
        d = np.load(p); oof[d["rows"]] = d["oof"]; tests[str(f)] = d["test"]
for f in range(5):
    q = fold == f
    if np.isfinite(oof[q]).all():
        print(f"fold {f}: AUC {auc(y[q], oof[q]):.6f} | mean {oof[q].mean():+.3f}, spread {oof[q].std():.3f} | test: mean {tests[str(f)].mean():+.3f}, spread {tests[str(f)].std():.3f}")
if np.isfinite(oof).all():
    print(f"all folds together: AUC {auc(y, oof):.6f}")
copies = [np.load(p) for p in sorted(OUT.glob("distil_copy*.npz"))]
if copies:
    t = np.concatenate([c["totals"] for c in copies])
    print(f"copies of the generator: {len(t)} readings, AUC of their mean on the train rows {auc(y, t.mean(0)[:len(y)]):.6f}")
np.savez(OUT / "distil_gpt2.npz", oof=oof, **{"test_" + k: v for k, v in tests.items()})
assert not any(p.returncode for p in running)
''')]
json.dump(dict(cells=cells, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")), nbformat=4, nbformat_minor=4), open(H + "/kaggle2/s6e12-distilgpt2-two-readings.ipynb", "w"), indent=1)
json.dump(dict(id="assersaadaoui/s6e12-distilgpt2-two-readings", title="S6E12 DistilGPT2 two readings", code_file="s6e12-distilgpt2-two-readings.ipynb", language="python", kernel_type="notebook", is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True, dataset_sources=["uditjain13/employee-attrition-and-hr-analytics-2026"], competition_sources=["playground-series-s6e12"], kernel_sources=[], model_sources=[]), open(H + "/kaggle2/kernel-metadata.json", "w"), indent=1)
open(H + "/run12.py", "w").write("\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code"))
