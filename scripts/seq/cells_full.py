FSETUP='''
SMOKE = bool(int(os.environ.get("SMOKE", "0")))
OUT = Path(os.environ.get("OUT", "/kaggle/working")); OUT.mkdir(exist_ok=True, parents=True)
IN = [Path(p) for p in os.environ.get("IN", "/kaggle/input").split(":")]
T0 = time.time()
HOURS = float(os.environ.get("HOURS", "8.3"))                     # no new networks after this time
FIRST_SET = int(os.environ.get("FIRST_SET", "0"))                 # number of the first column order
hours = lambda: (time.time() - T0) / 3600
clock = lambda: f"{(time.time() - T0) / 60:6.1f} min"


def find(name, part=""):
    hits = sorted(p for root in IN for p in root.rglob(name) if part in str(p))
    assert hits, f"{name} not found"
    return hits[0]


text = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)
train, test, orig = text(find("train.csv", "s6e12")), text(find("test.csv", "s6e12")), text(find("employee_attrition_hr_2026.csv"))
if SMOKE:
    train, test, orig = train.head(400), test.head(48), orig.head(64)
FEATS = [c for c in test.columns if c != "id"]
COLS = ["attrition"] + FEATS
y = (train["attrition"] == "Yes").to_numpy().astype(np.int32)
n, m = len(train), len(test)
FOLD = np.zeros(n, int)
for k, (_, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y)):
    FOLD[b] = k
print(f"JAX {jax.__version__} | {ND} x {jax.devices()[0].device_kind} | numbers: {DT.__name__}")
print(f"{n:,} train rows, {m:,} test rows, {len(orig):,} original rows, {len(FEATS)} columns, {y.mean():.4f} leave")
assert SMOKE or PLAT != "cpu", "no TPU or GPU in this session"
'''
FTEXT='''
GPT = find("model.safetensors", os.environ.get("GPT", "gpt2")).parent
bpe = BPE(GPT)
first, later, m_first, m_later, where = [], [], [], [], []         # one piece of text per (column, value): "name is value" and ", name is value"
for j, c in enumerate(COLS):
    values = sorted(set(train[c]) | set(orig[c]) | (set(test[c]) if j else set()))
    where.append({v: len(first) + i for i, v in enumerate(values)})
    a, b = bpe(f"{c} is"), bpe(f", {c} is")
    v = [bpe(" " + v) for v in values]
    first += [a + q for q in v]; later += [b + q for q in v]
    m_first += [len(a)] * len(v); m_later += [len(b)] * len(v)
END = 50256
VOCAB = sorted({END} | {t for q in first + later for t in q} | {t for x in range(1000) for s in (str(x), f" {x}") for t in bpe(s)})
small = {t: i for i, t in enumerate(VOCAB)}
EOS = small[END]
W = max(map(len, first + later))


def table(q):
    t = np.zeros((len(q), W), np.int16)
    for i, a in enumerate(q):
        t[i, :len(a)] = [small[x] for x in a]
    return t


TABLES = dict(first=table(first), later=table(later), n_first=np.array(list(map(len, first)), np.int32), n_later=np.array(list(map(len, later)), np.int32),
              m_first=np.array(m_first, np.int32), m_later=np.array(m_later, np.int32))
code = lambda d: np.stack([d[c].map(where[j]).to_numpy() if c in d else np.full(len(d), where[0]["No"]) for j, c in enumerate(COLS)], 1).astype(np.int16)
CODES, CODES_ORIG = np.concatenate([code(train), code(test)]), code(orig)
NO, YES = where[0]["No"], where[0]["Yes"]
length = lambda c: TABLES["n_later"][c].sum(1) + max(0, (TABLES["n_first"] - TABLES["n_later"]).max())
WIDE = int(max(length(CODES).max(), length(CODES_ORIG).max())) + 1         # the longest row and one end token


def row_text(D, seq, known):
    """seq (B, 28): pieces in reading order, the label in front; known = 0: the row is written without its label.
    Returns the tokens (B, WIDE), the column each token belongs to (28 = after the end) and whether it is part of a value."""
    B, K = seq.shape
    head = jnp.zeros((B, K), bool).at[:, 0].set(known).at[:, 1].set(~known)                  # the piece that starts the text has no comma
    tok = jnp.where(head[..., None], D["first"][seq], D["later"][seq]).astype(jnp.int32)
    ln = jnp.where(head, D["n_first"][seq], D["n_later"][seq]); ln = ln.at[:, 0].multiply(known)
    nm = jnp.where(head, D["m_first"][seq], D["m_later"][seq])
    end, at = jnp.cumsum(ln, 1), jnp.arange(WIDE)
    slot = (at[None, :, None] >= end[:, None, :]).sum(-1)
    s = jnp.minimum(slot, K - 1)
    w = at[None] - jnp.take_along_axis(end - ln, s, 1)
    ids = jnp.take_along_axis(tok.reshape(B, -1), s * W + jnp.clip(w, 0, W - 1), 1)
    return jnp.where(slot < K, ids, EOS), slot, (slot < K) & (w >= jnp.take_along_axis(nm, s, 1))


back = {i: t for t, i in small.items()}; words = {v: k for k, v in bpe.ids.items()}
show = lambda ids: "".join(words[back[int(t)]] for t in ids if int(t) != EOS).replace("\\u0120", " ")
a, slot, value = map(np.asarray, row_text(jax.tree.map(jnp.asarray, TABLES), jnp.asarray(CODES[:2].astype(np.int32)), jnp.array([True, False])))
print(f"{len(first):,} pieces, {len(VOCAB):,} tokens in use, longest row {WIDE - 1} tokens")
print("with label:   ", show(a[0])[:170]); print("without label:", show(a[1])[:170])
assert show(a[0]) == ", ".join(f"{c} is {train[c][0]}" for c in COLS) and show(a[1]) == ", ".join(f"{c} is {train[c][1]}" for c in FEATS)
'''
FNET='''
def full_logp(p, ids, drop, key=None):
    """log P of every next token (B, WIDE - 1); one end token is part of the row"""
    inp, tgt = ids[:, :-1], ids[:, 1:]
    keep = jnp.cumsum(ids == EOS, 1)[:, 1:] <= 1
    h = (p["wte"][inp] + p["wpe"][:inp.shape[1]]).astype(DS if key is None else DT)
    h = transformer(p, h, p["wte"].shape[1] // 64, key, drop)
    z = h.astype(jnp.float32) @ p["wte"].T
    return jnp.take_along_axis(jax.nn.log_softmax(z, -1), tgt[..., None], -1)[..., 0], keep


def reading(hp, u):
    """Random numbers (B, 28) -> column order (B, 28). The label comes first, except when the generator is copied; a network can also keep one fixed order."""
    u = jnp.where(hp["label_first"], u.at[:, 0].set(-1.0), u)
    return jnp.argsort(jnp.where(hp["fixed"], hp["rank"][None], u), 1)


def make_full_train():
    def loss_fn(p, data, idx, key, hp):
        a, b = jax.random.split(key)
        c, known = data["codes"][idx].astype(jnp.int32), data["known"][idx]
        o = reading(hp, jax.random.uniform(a, c.shape))
        ids, _, _ = row_text(data, jnp.take_along_axis(c, o, 1), known)
        lp, keep = full_logp(p, ids, hp["drop"], b)
        return -jnp.where(keep, lp, 0.0).sum() / keep.sum()

    def steps(state, data, idx, lr, hp):
        def step(s, x):
            i, r = x
            loss, g = jax.value_and_grad(lambda q: loss_fn(q, data, i, jax.random.fold_in(hp["key"], s["t"]), hp) * SCALE)(s["p"])
            t = s["t"] + 1
            p, a, b = adamw(s["p"], s["m"], s["v"], g, t.astype(jnp.float32), r)
            return dict(p=p, m=a, v=b, t=t), loss / SCALE
        return lax.scan(step, state, (idx, lr))
    return jax.pmap(steps, donate_argnums=(0,))


def make_full_score():
    """For one column order per row: log P(values | No), log P(values | Yes), log P(names | No), log P(names | Yes), and the evidence of each column"""
    def f(p, data, idx, hp, k):
        c, B = data["codes"][idx].astype(jnp.int32), len(idx)
        u = jax.random.uniform(jax.random.fold_in(jax.random.fold_in(hp["score_key"], k // 2), idx[0]), c.shape)
        o = reading(hp, jnp.where(k % 2 == 1, 1 - u, u))              # orders come in pairs: one and its reverse
        q = jnp.take_along_axis(c, o, 1)
        ids, slot, value = row_text(data, jnp.concatenate([q.at[:, 0].set(NO), q.at[:, 0].set(YES)]), jnp.ones(2 * B, bool))
        lp, keep = full_logp(p, ids, 0.0)
        slot, value = slot[:, 1:], value[:, 1:]
        v = jnp.where(value & (slot > 0), lp, 0.0)
        r = jnp.where(~value & (slot > 0) & keep, lp, 0.0).sum(1)
        by = jnp.einsum("bl,blk->bk", v[B:] - v[:B], jax.nn.one_hot(slot[:B], 29))[:, 1:28]
        s = v.sum(1)
        return jnp.stack([s[:B], s[B:], r[:B], r[B:]], 1), jnp.zeros((B, 27)).at[jnp.arange(B)[:, None], o[:, 1:] - 1].set(by)
    return jax.pmap(f)


def make_closeness(temps):
    """log P(values | own label) per row, at several temperatures"""
    def f(p, data, idx, hp, k):
        c = data["codes"][idx].astype(jnp.int32)
        o = reading(hp, jax.random.uniform(jax.random.fold_in(jax.random.fold_in(hp["score_key"], k), idx[0]), c.shape))
        ids, slot, value = row_text(data, jnp.take_along_axis(c, o, 1), jnp.ones(len(idx), bool))
        h = transformer(p, (p["wte"][ids[:, :-1]] + p["wpe"][:WIDE - 1]).astype(DS), p["wte"].shape[1] // 64)
        z = h.astype(jnp.float32) @ p["wte"].T
        ok = value[:, 1:] & (slot[:, 1:] > 0)
        return jnp.stack([jnp.where(ok, jnp.take_along_axis(jax.nn.log_softmax(z / t, -1), ids[:, 1:, None], -1)[..., 0], 0.0).sum() for t in temps]) / len(idx)
    return jax.pmap(f)


stack = lambda items: on_chips(jax.tree.map(lambda *a: np.stack(a), *items))
RANK = lambda number: np.r_[0, np.random.default_rng(1 + number).permutation(27).argsort() + 1].astype(np.float32)   # same fixed orders as in our short text runs


def settings(key, number=None, label_first=True, drop=0.1):
    """number: fixed column order with this number; None: every row in a new random order"""
    return dict(key=np.asarray(jax.random.PRNGKey(key)), score_key=np.asarray(jax.random.PRNGKey(key + 50_000)), drop=np.float32(drop), label_first=np.bool_(label_first),
                fixed=np.bool_(number is not None), rank=RANK(number or 0))


def warm_linear(peak, total, warm=300):
    s = np.arange(total)
    return (peak * np.minimum((s + 1) / warm, np.maximum(0, (total - s) / max(1, total - warm)))).astype(np.float32)


def fit_full(state, data, idx, lr, hp, tag, chunk, log_every):
    """idx (ND, steps, batch), lr (ND, steps); steps is a multiple of chunk"""
    t0, total = time.time(), idx.shape[1]
    for k, s in enumerate(range(0, total, chunk)):
        state, loss = TRAIN(state, data, on_chips(idx[:, s:s + chunk]), on_chips(lr[:, s:s + chunk]), hp)
        if k == 0:
            jax.block_until_ready(loss); t1 = time.time()
        if (k + 1) % log_every == 0 or s + chunk >= total:
            loss, done = np.asarray(loss), s + chunk
            speed = (time.time() - t1) / max(1, done - chunk)
            print(f"{clock()} | {tag} | step {done:>6}/{total} | loss {' '.join(f'{v:.4f}' for v in loss[:, -200:].mean(1))} | {1000 * speed:.0f} ms per step | {(total - done) * speed / 60:.0f} min left", flush=True)
    return state


TRAIN, SCORE = make_full_train(), make_full_score()
KNOWN_ALL = np.ones(n + m, bool)


def start_weights():
    w = load_safetensors(str(GPT / "model.safetensors"))
    w = {k.replace("transformer.", ""): v.astype(np.float32) for k, v in w.items()}
    names = dict(ln1_g="ln_1.weight", ln1_b="ln_1.bias", att_w="attn.c_attn.weight", att_b="attn.c_attn.bias", out_w="attn.c_proj.weight", out_b="attn.c_proj.bias",
                 ln2_g="ln_2.weight", ln2_b="ln_2.bias", fc_w="mlp.c_fc.weight", fc_b="mlp.c_fc.bias", pr_w="mlp.c_proj.weight", pr_b="mlp.c_proj.bias")
    layers = 1 if SMOKE else 1 + max(int(k.split(".")[1]) for k in w if k.startswith("h."))
    return dict(wte=w["wte.weight"][np.array(VOCAB)], wpe=w["wpe.weight"][:WIDE].copy(), h=[{a: w[f"h.{i}.{b}"] for a, b in names.items()} for i in range(layers)],
                lnf_g=w["ln_f.weight"], lnf_b=w["ln_f.bias"])
'''
FCOPY='''
COPY_EPOCHS = [int(e) for e in os.environ.get("COPY_EPOCHS", "60,60,60,60,60,60,60,60").split(",")]
CLOSE = make_closeness((1.0, 0.85, 0.7))


def closeness(state, hp):
    rows = np.random.default_rng(3).choice(n, 32 if SMOKE else 2048, replace=False).reshape(-1, 32).astype(np.int32)
    s = [np.asarray(CLOSE(state["p"], ALL_DATA, on_chips(np.broadcast_to(r, (ND, 32))), hp, np.full(ND, k, np.int32))) for k in range(1 if SMOKE else 4) for r in rows]
    return np.mean(s, 0)


def copy_generator():
    """GReaT: every original row in a new column order (label included), batch 16, AdamW 5e-5 falling to 0."""
    batch, epochs = 16, 1 if SMOKE else max(COPY_EPOCHS)
    per = len(CODES_ORIG) // batch
    idx, lr = [], []
    for c in range(ND):
        rng, e = np.random.default_rng([c, 11]), epochs if SMOKE else COPY_EPOCHS[c % len(COPY_EPOCHS)]
        idx.append(np.concatenate([rng.permutation(len(CODES_ORIG))[:per * batch].reshape(per, batch) for _ in range(epochs)]))
        s = np.arange(per * epochs); lr.append(np.maximum(0, 5e-5 * (1 - s / (per * e))).astype(np.float32))
    data = same_on_all_tree(dict(codes=CODES_ORIG, known=np.ones(len(CODES_ORIG), bool), **TABLES))
    chunk = len(idx[0]) // (2 if SMOKE else 30)
    steps = len(idx[0]) // chunk * chunk
    hp = stack([settings(5000 + c, label_first=False) for c in range(ND)])
    state = stack([jax.tree.map(np.asarray, adam_init(start_weights()))] * ND)
    look = stack([settings(1)] * ND)
    before = closeness(state, look)
    state = fit_full(state, data, np.stack(idx)[:, :steps].astype(np.int32), np.stack(lr)[:, :steps], hp, "copy of the generator", chunk, 5)
    s = closeness(state, look)
    print(f"{clock()} | log P(values) of a competition row, by temperature 1, 0.85, 0.7 | GPT-2 before: {before[0].round(2).tolist()}")
    for c in range(ND):
        print(f"   copy {c} ({COPY_EPOCHS[c % len(COPY_EPOCHS)]} epochs): {s[c].round(3).tolist()}")
    p = jax.tree.map(np.asarray, state["p"])
    return [jax.tree.map(lambda a: a[c], p) for c in range(ND)], s


same_on_all_tree = lambda tree: jax.tree.map(same_on_all, tree)
ALL_DATA = same_on_all_tree(dict(codes=CODES, known=KNOWN_ALL, **TABLES))
COPIES, CLOSENESS = copy_generator()
T_BEST = (1.0, 0.85, 0.7)[int(CLOSENESS.mean(0).argmax())]
for p in COPIES:                                                   # the generator writes at a lower temperature: the same as larger logits
    p["lnf_g"], p["lnf_b"] = p["lnf_g"] / T_BEST, p["lnf_b"] / T_BEST
RANKING = np.argsort(-CLOSENESS.max(1))
print("start of the next step: temperature", T_BEST, "| copies from the closest to the farthest:", RANKING.tolist())
'''
FPLAN='''
BATCH, SB = (8, 16) if SMOKE else (64, 256)


def make_data(jobs):
    """Per chip: all rows, the labels of the hidden fold and of test blanked"""
    out = []
    for j in jobs:
        c = CODES.copy(); hide = np.r_[FOLD == j["fold"], np.ones(m, bool)]
        c[hide, 0] = NO
        out.append(dict(codes=c, known=~hide, **TABLES))
    return stack(out)


def seconds_per_step():
    """The speed decides how many epochs and column orders fit in the session."""
    state = stack([jax.tree.map(np.asarray, adam_init(COPIES[0]))] * ND)
    hp, k = stack([settings(1)] * ND), 4 if SMOKE else 100
    idx = on_chips(np.random.default_rng(0).integers(0, n, (ND, k, BATCH)).astype(np.int32)); lr = on_chips(np.zeros((ND, k), np.float32))
    for _ in range(2):
        t = time.time(); state, loss = TRAIN(state, ALL_DATA, idx, lr, hp); jax.block_until_ready(loss); a = (time.time() - t) / k
    rows = on_chips(np.random.default_rng(0).integers(0, n, (ND, SB)).astype(np.int32))
    for i in range(2 if SMOKE else 12):
        if i == (1 if SMOKE else 2):
            t = time.time()
        r = SCORE(state["p"], ALL_DATA, rows, hp, np.full(ND, i, np.int32)); jax.block_until_ready(r)
    return a, (time.time() - t) / (1 if SMOKE else 10)


STEP, SCORING = seconds_per_step()
PER_EPOCH = int((FOLD != 0).sum()) // BATCH
nv = max(np.bincount(FOLD))
score_hours = lambda kv, kt: (kv * -(-nv // SB) + kt * -(-m // SB)) * SCORING / 3600
EPOCHS = 1 if SMOKE else int(os.environ.get("EPOCHS", "5"))
KV, KT = (2, 2) if SMOKE else (16, 4)
print(f"{clock()} | {1000 * STEP:.0f} ms per training step, {1000 * SCORING:.0f} ms per {SB} scored rows")
print(f"one round: {EPOCHS} epochs = {EPOCHS * PER_EPOCH * STEP / 3600:.2f} h, scoring one fixed order {score_hours(1, 1):.2f} h, {KV} + {KT} random orders {score_hours(KV, KT):.2f} h")
'''
FRUN='''
RES = {}                                                           # (kind, set number) -> scores of the finished folds


def full_round(jobs, tag):
    """jobs: one dict(kind, set, fold) per chip. kind "fixed": one column order per set; "random": a new order for every row; "+free" also reads rows without label."""
    t = time.time()
    data = make_data(jobs)
    parts = 2 if SMOKE else 100
    steps = EPOCHS * PER_EPOCH // parts * parts
    idx = []
    for j in jobs:
        rng = np.random.default_rng([j["set"], j["fold"], 13])
        rows = np.where(FOLD != j["fold"])[0]
        if "free" in j["kind"]:
            rows = np.arange(n + m)
        need = steps * BATCH
        idx.append(np.concatenate([rng.permutation(rows) for _ in range(-(-need // len(rows)))])[:need].reshape(steps, BATCH).astype(np.int32))
    fixed = ["fixed" in j["kind"] for j in jobs]
    hp = stack([settings(7000 + 10 * j["set"] + j["fold"], j["set"] if f else None) for j, f in zip(jobs, fixed)])
    state = stack([jax.tree.map(np.asarray, adam_init(COPIES[RANKING[j["set"] % ND]])) for j in jobs])
    print(f"{clock()} | {tag} | ready in {time.time() - t:.0f} s | {[(j['kind'], j['set'], j['fold']) for j in jobs]}", flush=True)
    state = fit_full(state, data, np.stack(idx), np.broadcast_to(warm_linear(7e-5, steps), (ND, steps)), hp, tag, steps // parts, 10)
    t = time.time()
    kv, kt = (1, 1) if all(fixed) else (KV, KT)
    vr = [np.where(FOLD == j["fold"])[0] for j in jobs]
    val, vby = many_scores(state["p"], data, vr, hp, range(kv))
    tst, tby = many_scores(state["p"], data, [n + np.arange(m)] * ND, hp, [100 + 2 * j["fold"] for j in jobs] if kt == 1 else range(100, 100 + kt), kt == 1)
    print(f"{clock()} | {tag} | scored in {(time.time() - t) / 60:.1f} min", flush=True)
    for c, (j, f) in enumerate(zip(jobs, fixed)):
        k = (j["kind"], j["set"])
        r = RES.setdefault(k, dict(oof=np.zeros((n, 1 if f else KV, 4), np.float32), test=np.zeros((5, m, 1 if f else KT, 4), np.float32), by_oof=np.zeros((n, 27), np.float32),
                                   by_test=np.zeros((m, 27), np.float32), done=np.zeros(5, bool)))
        if r["done"][j["fold"]]:
            continue
        a = r["oof"].shape[1]; b = r["test"].shape[2]
        r["oof"][vr[c]] = val[c, :len(vr[c]), :a]; r["test"][j["fold"]] = tst[c, :, :b]
        r["by_oof"][vr[c]] = vby[c, :len(vr[c])]; r["by_test"] += tby[c]; r["done"][j["fold"]] = True
        s = r["oof"][vr[c]]; t1 = y[vr[c]]
        print(f"   {k[0]} {k[1]}, fold {j['fold']}: AUC {auc(t1, combine(s)):.6f}" + ("" if f else " | 1, 2, 4, 8 orders: " + " ".join(f"{auc(t1, combine(s[:, :q])):.6f}" for q in (1, 2, 4, 8) if q < s.shape[1])
              + f" | log of the mean: {auc(t1, combine(s, 1.0)):.6f}, names too: {auc(t1, combine(s, 1.0, True)):.6f}"), flush=True)
    save_full()
    return state


def many_scores(p, data, rows, hp, orders, per_chip=False):
    """rows: one array per chip. Returns (ND, n, orders, 4) and the mean evidence per column (ND, n, 27)"""
    size = max(map(len, rows))
    grid = np.stack([np.r_[r, np.repeat(r[-1:], size - len(r))] for r in rows]).astype(np.int32)
    pad = -size % SB
    grid = np.concatenate([grid, np.repeat(grid[:, -1:], pad, 1)], 1)
    orders = [np.array(orders, np.int32)] if per_chip else [np.full(ND, k, np.int32) for k in orders]
    out, by = np.zeros((ND, size, len(orders), 4), np.float32), np.zeros((ND, size + pad, 27), np.float32)
    for q, k in enumerate(orders):
        wait = []
        for i in range(0, size + pad, SB):
            wait.append((i, SCORE(p, data, on_chips(grid[:, i:i + SB]), hp, k)))
            if len(wait) > 8 or i + SB >= size + pad:                # a few batches at a time, so the chips never wait for the host
                while wait and (len(wait) > 4 or i + SB >= size + pad):
                    a, (s, e) = wait.pop(0)
                    s = np.asarray(s)[:, :max(0, size - a)]
                    out[:, a:a + SB, q] = s; by[:, a:a + SB] += np.asarray(e)
    return out, by[:, :size] / len(orders)


def combine(s, temp=None, names=False):
    """(rows, orders, 4) -> log odds. temp None: mean over the orders; a number: log of the mean probability"""
    a = s[..., :2] + (s[..., 2:] if names else 0)
    if temp is None:
        return (a[..., 1] - a[..., 0]).mean(1)
    top = a.max((1, 2), keepdims=True)
    e = np.log(np.exp((a - top) / temp).mean(1))
    return e[:, 1] - e[:, 0]


def save_full():
    for (kind, k), r in RES.items():
        np.savez(OUT / f"full_{kind.replace('+', '_')}_{k}.npz", **{a: b.astype(np.float16) if a.startswith("by") else b for a, b in r.items()})


longest, number = 0.0, 0


def try_round(jobs):
    global longest, number
    if hours() + 1.03 * longest > HOURS:
        print("time is up"); return False
    t = time.time(); number += 1
    try:
        full_round((jobs * ND)[:ND], f"round {number}")
    except Exception:
        traceback.print_exc(); return False
    longest = max(longest, (time.time() - t) / 3600)
    return True


S0 = FIRST_SET
opening = [dict(kind="fixed", set=S0, fold=f) for f in range(5)] + [dict(kind="random", set=S0, fold=f) for f in range(3)]
ok = try_round(opening[:ND - 1] + opening[5:6] if ND < 8 else opening)
'''
FPROD='''
def fold_auc(kind, k, f):
    r = RES.get((kind, k))
    return auc(y[FOLD == f], combine(r["oof"][FOLD == f])) if r is not None and r["done"][f] else np.nan


gain = np.nanmean([fold_auc("random", S0, f) - fold_auc("fixed", S0, f) for f in range(3)])
KIND = os.environ.get("KIND") or ("random" if gain > 0.0003 else "fixed")
print(f"random orders minus one fixed order: {gain:+.6f} | used for the other rounds: {KIND}")
queue = [dict(kind=KIND, set=S0 + k, fold=f) for k in range(40) for f in range(5)]
queue = [j for j in queue if not (RES.get((j["kind"], j["set"])) is not None and RES[j["kind"], j["set"]]["done"][j["fold"]])]
while ok and queue:
    part, queue = queue[:ND], queue[ND:]
    ok = try_round(part)
    for kind in dict.fromkeys(k[0] for k in RES):
        have = [k for k in RES if k[0] == kind]
        for f in range(5):
            s = [combine(RES[k]["oof"][FOLD == f]) for k in have if RES[k]["done"][f]]
            if s:
                print(f"   {kind}, fold {f}: mean of {len(s)} networks {auc(y[FOLD == f], np.mean(s, 0)):.6f}", flush=True)
'''
FEND='''
def standard(s):
    out = np.empty(n)
    for f in range(5):
        out[FOLD == f] = (s[FOLD == f] - s[FOLD == f].mean()) / s[FOLD == f].std()
    return out


for k, r in RES.items():
    if r["done"].all():
        print(k, "all folds: AUC", round(auc(y, standard(combine(r["oof"]))), 6))
full = [k for k in RES if RES[k]["done"].all()]
if len(full) > 1:
    print("mean of", len(full), "sets: AUC", round(auc(y, np.mean([standard(combine(RES[k]["oof"])) for k in full], 0)), 6))
print(f"finished after {clock()}")
'''
