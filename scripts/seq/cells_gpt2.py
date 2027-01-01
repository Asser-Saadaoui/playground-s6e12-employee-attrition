GTOK='''
GPT = find("model.safetensors", os.environ.get("GPT", "gpt2")).parent
bpe, orig = BPE(GPT), text(find("employee_attrition_hr_2026.csv"))
COLS, NAME = ["attrition"] + FEATS, 100_000                        # NAME + j = one new token for the name of column j
pieces, where = [], []
for j, c in enumerate(COLS):
    values = sorted(set(train[c]) | set(orig[c]) | (set(test[c]) if j else set()))
    where.append({v: len(pieces) + i for i, v in enumerate(values)})
    pieces += [[NAME + j] + bpe(" " + v) for v in values]
END = 50256
numbers = {t for x in range(1000) for s in (str(x), f" {x}") if len(bpe(s)) == 1 for t in bpe(s)}
VOCAB = sorted({END} | numbers | {t for q in pieces for t in q})
small = {t: i for i, t in enumerate(VOCAB)}
TABLE = np.full((len(pieces), max(map(len, pieces))), -1, np.int64)
for i, q in enumerate(pieces):
    TABLE[i, :len(q)] = [small[t] for t in q]
code = lambda d: np.stack([d[c].map(where[j]).to_numpy() if c in d else np.full(len(d), where[0]["No"]) for j, c in enumerate(COLS)], 1)
CODES, CODES_ORIG = np.concatenate([code(train), code(test)]), code(orig)
WIDE = 97                                                          # longest row: 92 tokens and the end token
IDS = dict(eos=np.int32(small[END]), name0=np.int32(small[NAME]), yes=np.int32(small[bpe(" Yes")[0]]), no=np.int32(small[bpe(" No")[0]]))
START_GPT = gpt2_params(GPT, VOCAB, {j: f", {c} is" for j, c in enumerate(COLS)}, bpe)
if SMOKE:
    START_GPT["h"] = START_GPT["h"][:1]
back = {i: t for t, i in small.items()}; words = {v: k for k, v in bpe.ids.items()}
row = pack(TABLE, CODES[:1], np.arange(28), WIDE, IDS["eos"])[0]
print(len(VOCAB), "tokens in use | row 0:", " ".join(COLS[back[t] - NAME] + "=" if back[t] >= NAME else words[back[t]].replace("\\u0120", "") for t in row[:26]), "...")


def gpt2_order(number):
    return np.random.default_rng(1 + number).permutation(27) + 1


def warm_linear(peak, total, warm=300):
    s = np.arange(total)
    return (peak * np.minimum((s + 1) / warm, np.maximum(0, (total - s) / max(1, total - warm)))).astype(np.float32)


GTRAIN, GSCORE = make_train(gpt2_loss, 0.0, False), make_gpt2_score()
per_chip = lambda items: on_chips(jax.tree.map(lambda *a: np.stack(a)[:, None], *items))
'''
GPRE='''
def pretrain(seeds):
    """The 5,000 original rows, 60 epochs, batch 16, lr 5e-5, every row in a new column order."""
    epochs, batch = (1 if SMOKE else 60), 16
    k = 64 if SMOKE else len(CODES_ORIG)
    per = k // batch
    data = []
    for s in seeds:
        rng = np.random.default_rng([s, 11])
        rows = np.concatenate([rng.permutation(len(CODES_ORIG))[:k][:per * batch] for _ in range(epochs)])
        data.append(dict(ids=pack(TABLE, CODES_ORIG[rows], rng.random((len(rows), 28)).argsort(1), WIDE, IDS["eos"])))
    steps = per * epochs // (2 if SMOKE else 20) * (2 if SMOKE else 20)
    idx = np.broadcast_to(np.arange(steps * batch, dtype=np.int32).reshape(steps, batch), (ND, 1, steps, batch))
    hp = per_chip([dict(key=np.asarray(jax.random.PRNGKey(5000 + s)), drop=np.float32(0.1), **IDS) for s in seeds])
    state = per_chip([jax.tree.map(np.asarray, adam_init(START_GPT))] * ND)
    state = fit(GTRAIN, state, per_chip(data), idx, np.broadcast_to(warm_linear(5e-5, steps), (ND, 1, steps)), hp, "GPT-2, original rows", steps // (2 if SMOKE else 20), 5)
    p = jax.tree.map(np.asarray, state["p"])
    return [jax.tree.map(lambda a: a[c, 0], p) for c in range(ND)]


try:
    FIRST = pretrain(list(range(ND)))
except Exception:
    traceback.print_exc(); FIRST = None
'''
GPROD='''
KG = 2 if SMOKE else 40
GOOF, GTST = np.full((KG, n), np.nan, np.float32), np.zeros((KG, m), np.float32)
GDONE = np.zeros((KG, 5), bool)
GBY_OOF, GBY_TST = np.zeros((n, 27), np.float32), np.zeros((m, 27), np.float32)


def gsave():
    np.savez(OUT / "gpt2_orders.npz", oof=GOOF[GDONE.any(1)], test=GTST[GDONE.any(1)] / np.maximum(1, GDONE[GDONE.any(1)].sum(1))[:, None], done=GDONE[GDONE.any(1)])
    if GDONE.any(0).all():
        np.savez(OUT / "gpt2_by_column.npz", oof=(GBY_OOF / GDONE.sum(0)[FOLD][:, None]).astype(np.float16), test=(GBY_TST / GDONE.sum()).astype(np.float16), columns=np.array(FEATS))


def gpt2_round(jobs, tag):
    """jobs: one (fold, order number) per chip. 5 epochs, batch 64, lr 7e-5, label first, then one fixed column order."""
    batch, parts = (16, 2) if SMOKE else (64, 50)
    t = time.time()
    with ThreadPoolExecutor(4) as ex:
        data = list(ex.map(lambda j: dict(ids=pack(TABLE, CODES, np.r_[0, gpt2_order(j[1])], WIDE, IDS["eos"])), jobs))
    data = per_chip(data)
    idx = [batches(np.random.default_rng([k, f, 13]), np.where(FOLD != f)[0][:200 if SMOKE else None], batch, 1 if SMOKE else 5) for f, k in jobs]
    steps = len(idx[0]) // parts * parts
    idx = np.stack([i[:steps] for i in idx])[:, None]
    hp = per_chip([dict(key=np.asarray(jax.random.PRNGKey(7000 + 10 * k + f)), drop=np.float32(0.1), **IDS) for f, k in jobs])
    state = per_chip([jax.tree.map(np.asarray, adam_init(FIRST[k % ND])) for f, k in jobs])
    print(f"{clock()} | {tag} | data ready in {time.time() - t:.0f} s | {jobs}", flush=True)
    state = fit(GTRAIN, state, data, idx, np.broadcast_to(warm_linear(7e-5, steps), (ND, 1, steps)), hp, tag, steps // parts, 5)
    t = time.time()
    a, b = score_rows(GSCORE, state["p"], data, [np.r_[np.where(FOLD == f)[0], n + np.arange(m)] for f, _ in jobs], hp, 64 if SMOKE else 512)
    print(f"{clock()} | {tag} | scored in {(time.time() - t) / 60:.1f} min", flush=True)
    for c, (f, k) in enumerate(jobs):
        rows = np.where(FOLD == f)[0]; q = len(rows); cols = gpt2_order(k) - 1
        if GDONE[k, f]:
            continue
        GOOF[k, rows], GDONE[k, f] = a[c, 0, :q], True
        GTST[k] += a[c, 0, q:q + m]
        GBY_OOF[np.ix_(rows, cols)] += b[c, 0, :q, 1:28]
        GBY_TST[:, cols] += b[c, 0, q:q + m, 1:28]
        print(f"   order {k}, fold {f}: AUC {auc(y[rows], GOOF[k, rows]):.6f}", flush=True)


jobs, longest = [(f, k) for k in range(KG) for f in range(5)], 0
if FIRST is not None and ND > 1:
    for r in range(0, len(jobs), ND):
        if (time.time() - T0 + 1.05 * longest) / 3600 > HOURS:
            print("time is up"); break
        t, part = time.time(), jobs[r:r + ND]
        try:
            gpt2_round(part + jobs[:ND - len(part)], f"GPT-2 round {r // ND + 1}")
        except Exception:
            traceback.print_exc(); break
        longest = max(longest, time.time() - t)
        have = GDONE.sum(0)
        for f in np.where(have > 0)[0]:
            rows = FOLD == f
            print(f"   fold {f}: mean of {have[f]} orders {auc(y[rows], np.nanmean(GOOF[:, rows], 0)):.6f}", flush=True)
        gsave()
'''
GEND='''
def standard(s):
    out = np.empty(n)
    for f in range(5):
        out[FOLD == f] = (s[FOLD == f] - s[FOLD == f].mean()) / s[FOLD == f].std()
    return out


if GDONE.any(0).all():
    g = np.nanmean(GOOF, 0)
    print(f"GPT-2: {GDONE.sum()} networks | AUC {auc(y, standard(g)):.6f}")
    if DONE.all(1).any():
        s = OOF[DONE.all(1)].mean(0)
        print(f"small networks: AUC {auc(y, standard(s)):.6f}")
        for w in (0.3, 0.5, 0.7):
            print(f"{w:.1f} x GPT-2 + {1 - w:.1f} x small networks: AUC {auc(y, w * standard(g) + (1 - w) * standard(s)):.6f}")
print(f"finished after {clock()}")
'''
