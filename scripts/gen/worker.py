import json, math, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from pathlib import Path
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

GPU, JOBS = int(sys.argv[1]), json.loads(sys.argv[2])
SMOKE = bool(int(os.environ.get("SMOKE", "0")))
OUT, IN = Path(os.environ.get("OUT", "/kaggle/working")), Path(os.environ.get("IN", "/kaggle/input"))
DEV = torch.device(f"cuda:{GPU}" if torch.cuda.is_available() else "cpu")
T0 = time.time()
say = lambda *a: print(f"{(time.time() - T0) / 60:6.1f} min | gpu{GPU} |", *a, flush=True)
find = lambda name, part="": sorted(p for p in IN.rglob(name) if part in str(p))[0]
text = lambda p, **k: pd.read_csv(p, dtype=str, keep_default_na=False, **k)

orig, comp = text(find("employee_attrition_hr_2026.csv")), text(find("train.csv", "s6e12"))
FEATS = [c for c in comp.columns if c not in ("id", "attrition")]
COLS = ["attrition"] + FEATS
tok = GPT2TokenizerFast.from_pretrained(os.environ.get("TOK", "gpt2"))
enc = lambda s: tok(s, add_special_tokens=False).input_ids

# text of one row, as the library GReaT writes it: "age is 38, gender is Female, ...": one token list per (column, value)
first, later, name_len, where = [], [], [], []
for j, c in enumerate(COLS):
    values = sorted(set(orig[c]) | set(comp[c]))
    where.append({v: len(first) + i for i, v in enumerate(values)})
    first += [enc(f"{c} is {v}") for v in values]
    later += [enc(f", {c} is {v}") for v in values]
    name_len += [len(enc(f", {c} is"))] * len(values)
END = tok.eos_token_id
used = sorted({END} | {t for q in first + later for t in q} | {t for x in range(1000) for t in enc(f" {x}") + enc(str(x))})
small = {t: i for i, t in enumerate(used)}
W = max(map(len, first + later))
table = lambda q: torch.tensor([[small[t] for t in a] + [-1] * (W - len(a)) for a in q], device=DEV)
FIRST, LATER, NAMELEN = table(first), table(later), torch.tensor(name_len, device=DEV)
code = lambda d: torch.tensor(np.stack([d[c].map(where[j]).to_numpy() for j, c in enumerate(COLS)], 1), device=DEV)
CO, CC = code(orig), code(comp)
YES, NO = where[0]["Yes"], where[0]["No"]
EOS = small[END]
y = (comp.attrition == "Yes").to_numpy()
if GPU == 0:
    say(f"{len(used)} tokens in use; original rows {len(orig)}, columns {len(COLS)}; longest value text {W} tokens")
    say("example:", tok.decode([t for q in [first[CO[0, 0]]] + [later[CO[0, j]] for j in range(1, 6)] for t in q]))


def pack(codes):
    """codes in reading order (B, 28) -> ids, kind (0 = name, 1 = value, 2 = padding), slot"""
    t = LATER[codes].clone(); t[:, 0] = FIRST[codes[:, 0]]
    ok = t >= 0
    B, at, ln = len(codes), ok.view(len(codes), -1).long().cumsum(1).view_as(ok) - 1, ok.view(len(codes), -1).sum(1)
    L = int(ln.max())
    r, k, w = ok.nonzero(as_tuple=True)
    ids = torch.full((B, L), EOS, device=DEV); kind = torch.full((B, L), 2, device=DEV); slot = torch.zeros((B, L), dtype=torch.long, device=DEV)
    ids[r, at[r, k, w]] = t[r, k, w]
    kind[r, at[r, k, w]] = (w >= NAMELEN[codes[r, k]] - (k == 0).long()).long()
    slot[r, at[r, k, w]] = k
    return ids, kind, slot


def base_model(name):
    net = GPT2LMHeadModel.from_pretrained(os.environ.get("LLM_" + name.replace("/", "_").replace("-", "_"), name), attn_implementation="sdpa")
    e = net.transformer.wte.weight.data[torch.tensor(used)].clone()
    d = e.shape[1]
    net.config.vocab_size, net.config.use_cache, net.config.eos_token_id, net.config.pad_token_id, net.config.bos_token_id = len(used), False, EOS, EOS, EOS
    net.transformer.wte = torch.nn.Embedding(len(used), d); net.lm_head = torch.nn.Linear(d, len(used), bias=False)
    net.transformer.wte.weight.data.copy_(e); net.lm_head.weight = net.transformer.wte.weight
    net.generation_config.eos_token_id = net.generation_config.pad_token_id = net.generation_config.bos_token_id = EOS
    return net.to(DEV)


def logits(net, ids):
    with torch.autocast(DEV.type, dtype=torch.float16 if DEV.type == "cuda" else torch.bfloat16):
        return net(input_ids=ids).logits.float()


TEMPS = (1.0, 0.85, 0.7, 0.6)
rng = np.random.default_rng(5)
EVAL = torch.tensor(rng.choice(len(comp), 40 if SMOKE else 8000, replace=False), device=DEV)
ORDERS = [torch.tensor(np.r_[0, rng.permutation(27) + 1], device=DEV) for _ in range(2 if SMOKE else 8)]


@torch.no_grad()
def closeness(net):
    """log P(values | own label) per row on 2,000 competition rows and 4 orders, at temperature 1 and 0.7"""
    net.eval(); s = np.zeros(2); rows = EVAL[:20 if SMOKE else 2000]
    for o in ORDERS[:4]:
        for i in range(0, len(rows), 64):
            ids, kind, slot = pack(CC[rows[i:i + 64]][:, o]); z = logits(net, ids)[:, :-1]; keep = (kind[:, 1:] == 1) & (slot[:, 1:] > 0)
            for c, T in enumerate((1.0, 0.7)): s[c] += ((z / T).log_softmax(-1).gather(-1, ids[:, 1:, None])[..., 0] * keep).sum().item()
    net.train()
    return s / len(rows) / len(ORDERS[:4])


def train(name, epochs, batch, seed):
    """What GReaT does: every row in a fresh random column order (label included), loss on all tokens and on the padding, AdamW 5e-5 falling to 0."""
    torch.manual_seed(seed)
    net = base_model(name); net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=5e-5, weight_decay=0.0, fused=DEV.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=DEV.type == "cuda")
    per = -(-len(CO) // batch); total = per * epochs if not SMOKE else 6
    s, t, logs, check = 0, time.time(), [], {max(1, int(per * e)) for e in (5, 10, 20, 30, 40, 60, 80, 100, 125)} if not SMOKE else {3}
    while s < total:
        perm = torch.randperm(len(CO), device=DEV)
        for i in range(0, len(CO), batch):
            if s >= total: break
            c = CO[perm[i:i + batch]]
            ids, _, _ = pack(c.gather(1, torch.rand(c.shape, device=DEV).argsort(1)))
            loss = F.cross_entropy(logits(net, ids)[:, :-1].reshape(-1, len(used)), ids[:, 1:].reshape(-1))
            for g in opt.param_groups: g["lr"] = 5e-5 * (1 - s / total)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); scaler.step(opt); scaler.update()
            s += 1; logs.append(loss.detach())
            if s in check and s < total: q = closeness(net); say(f"   {name} {epochs} epochs | after {s / per:.0f} epochs: values at T=1 {q[0]:.3f}, at T=0.7 {q[1]:.3f} | loss {torch.stack(logs[-200:]).mean():.4f}")
            if s % max(1, total // 5) == 0: say(f"   step {s}/{total} | loss {torch.stack(logs[-200:]).mean():.4f} | {1000 * (time.time() - t) / s:.0f} ms per step")
    net.eval()
    return net


@torch.no_grad()
def likelihood(net):
    """log P(row | label, order) at several temperatures: names and values apart; share of value tokens outside the 50 most likely ones"""
    res = torch.zeros(len(ORDERS), 2, len(TEMPS), 2, len(EVAL), device=DEV); cut = torch.zeros(2, device=DEV)
    for a, o in enumerate(ORDERS):
        for i in range(0, len(EVAL), 64):
            q = CC[EVAL[i:i + 64]]
            for b, lab in enumerate((NO, YES)):
                p = q.clone(); p[:, 0] = lab
                ids, kind, slot = pack(p[:, o]); z = logits(net, ids)[:, :-1]; tgt = ids[:, 1:, None]; kd, sl = kind[:, 1:], slot[:, 1:]
                for c, T in enumerate(TEMPS):
                    lp = (z / T).log_softmax(-1).gather(-1, tgt)[..., 0]
                    for d in (0, 1): res[a, b, c, d, i:i + 64] = (lp * ((kd == d) & (sl > 0))).sum(1)
                own = (q[:, 0] == lab)[:, None] & (kd == 1) & (sl > 0)
                out = (z > z.gather(-1, tgt)).sum(-1) >= 50
                cut += torch.stack([(out & own).sum(), own.sum()])
    return res.cpu().numpy(), (cut[0] / cut[1]).item()


def auc(t, s):
    r = pd.Series(s).rank().to_numpy(); p = t.sum()
    return (r[t].sum() - p * (p + 1) / 2) / (p * (len(t) - p))


@torch.no_grad()
def sample(net, rows):
    """GReaT's own sampling: the label first (at its original rate), then token by token, temperature 0.7, 50 most likely tokens"""
    net.config.use_cache = True; yes = (orig.attrition == "Yes").mean(); out = []
    lab = np.random.default_rng(1).random(rows) < yes
    step = 512 if net.config.n_embd <= 768 else 160
    for i in range(0, rows, step):
        p = torch.stack([torch.cat([FIRST[YES if v else NO][FIRST[YES if v else NO] >= 0], torch.tensor([small[enc(",")[0]]], device=DEV)]) for v in lab[i:i + step]])
        with torch.autocast(DEV.type, dtype=torch.float16 if DEV.type == "cuda" else torch.bfloat16):
            g = net.generate(p, attention_mask=torch.ones_like(p), max_length=40 if SMOKE else 330, do_sample=True, temperature=0.7, top_k=50)
        out += [tok.decode([used[t] for t in q if t != EOS]) for q in g.tolist()]
    net.config.use_cache = False
    rec = [dict([(b.split(" is ", 1) + [""])[:2] for b in q.split(", ")][::-1]) for q in out]                   # the first mention of a column counts
    order = [[b.split(" is ", 1)[0] for b in q.split(", ")][1:] for q in out]
    return pd.DataFrame(rec).reindex(columns=COLS), order


for job in JOBS:
    name, epochs, batch, seed = job["llm"], job["epochs"], job["batch"], job.get("seed", 0)
    tag = f"{name.split('/')[-1]}_e{epochs}_b{batch}_s{seed}"
    try:
        t = time.time(); say("start", tag); net = train(name, epochs, batch, seed); minutes = (time.time() - t) / 60
        res, cut = likelihood(net); lab = y[EVAL.cpu().numpy()].astype(int); n = len(lab)
        r = dict(replica=tag, minutes=round(minutes, 1), outside_top50=round(cut, 5))
        for c, T in enumerate(TEMPS):
            own = res[:, lab, c, :, np.arange(n)]                                                               # (rows, orders, names / values)
            tot = res[:, :, c].sum(2); lse = lambda a: np.logaddexp.reduce(a, 0) - math.log(len(a))
            r |= {f"values_T{T}": round(own[..., 1].mean(), 3), f"names_T{T}": round(own[..., 0].mean(), 2), f"auc_mean_T{T}": round(auc(lab == 1, (tot[:, 1] - tot[:, 0]).mean(0)), 5),
                  f"auc_lse_T{T}": round(auc(lab == 1, lse(tot[:, 1]) - lse(tot[:, 0])), 5)}
        r["spread_over_orders"] = round(float(res[:, lab, 2, 1, np.arange(n)].std(1).mean()), 3)
        t = time.time(); S, order = sample(net, 8 if SMOKE else 6144)
        good = S.notna().all(axis=1) & np.array([len(o) == 27 and len(set(o)) == 27 for o in order]); G = S[good]
        ref = comp.iloc[np.random.default_rng(2).choice(len(comp), max(1, len(G)), replace=False)]
        tv = lambda a, b: 0.5 * (a.value_counts(normalize=True).sub(b.value_counts(normalize=True), fill_value=0)).abs().sum()
        few = [c for c in COLS if comp[c].nunique() <= 100]
        r |= dict(complete_rows=round(good.mean(), 4), income_known=round(G.monthly_income.isin(set(orig.monthly_income)).mean(), 4), yes_rate=round((G.attrition == "Yes").mean(), 4),
                  tv_values=round(np.mean([tv(G[c], comp[c]) for c in few]), 4), tv_noise=round(np.mean([tv(ref[c], comp[c]) for c in few]), 4),
                  training_hours_values=G.training_hours.nunique(), commute_values=G.commute_minutes.nunique(), sampling_minutes=round((time.time() - t) / 60, 1))
        f = pd.Series([o[0] for o in order if o]).value_counts(normalize=True).round(3).head(6); r["first_columns"] = f.to_dict()
        G.head(3000).to_csv(OUT / f"sample_{tag}.csv", index=False)
        pd.Series([" ".join(o) for o in np.array(order, dtype=object)[good.to_numpy()]][:3000]).to_csv(OUT / f"order_{tag}.csv", index=False)
        json.dump(r, open(OUT / f"result_{tag}.json", "w"), default=float)
        say("RESULT", json.dumps(r, default=float))
        torch.save({k: v.half() for k, v in net.state_dict().items()}, OUT / f"replica_{tag}.pt") if job.get("keep") else None
        del net; torch.cuda.empty_cache() if DEV.type == "cuda" else None
    except Exception as e:
        import traceback; traceback.print_exc(); say("FAILED", tag, e)
