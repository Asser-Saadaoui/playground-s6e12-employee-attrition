NET='''
def encoder(p, h, heads, key=None, rate=0.0):
    """Pre-norm transformer that reads the whole row at once. Queries and keys are normalised, which keeps long training stable."""
    B, L, D = h.shape
    unit = lambda a, g: (lambda z: z * lax.rsqrt(jnp.square(z).mean(-1, keepdims=True) + 1e-6) * g)(a.astype(jnp.float32)).astype(h.dtype)
    keys = None if key is None else jax.random.split(key, 2 * len(p["h"]))
    for i, q in enumerate(p["h"]):
        x = dense(layer_norm(h, q["ln1_g"], q["ln1_b"]), q["att_w"], q["att_b"])
        Q, K, V = (a.reshape(B, L, heads, D // heads) for a in jnp.split(x, 3, -1))
        a = jnp.einsum("bqhd,bkhd->bhqk", unit(Q, q["q_g"]), unit(K, q["k_g"])).astype(jnp.float32) / math.sqrt(D // heads)
        a = jax.nn.softmax(a, -1).astype(h.dtype)
        x = dense(jnp.einsum("bhqk,bkhd->bqhd", a, V).reshape(B, L, D), q["out_w"], q["out_b"])
        h = h + (x if key is None else dropout(keys[2 * i], x, rate))
        x = dense(layer_norm(h, q["ln2_g"], q["ln2_b"]), q["fc_w"], q["fc_b"])
        x = dense(jax.nn.gelu(x, approximate=True), q["pr_w"], q["pr_b"])
        h = h + (x if key is None else dropout(keys[2 * i + 1], x, rate))
    return layer_norm(h, p["lnf_g"], p["lnf_b"])


def enc_init(rng, V, S, D, layers, heads):
    n = lambda *s, sd=0.02: rng.normal(0, sd, s).astype(np.float32)
    z = lambda *s: np.zeros(s, np.float32)
    sd = 0.02 / math.sqrt(2 * layers)
    lay = lambda: dict(ln1_g=z(D) + 1, ln1_b=z(D), att_w=n(D, 3 * D), att_b=z(3 * D), q_g=z(D // heads) + 1, k_g=z(D // heads) + 1, out_w=n(D, D, sd=sd), out_b=z(D),
                       ln2_g=z(D) + 1, ln2_b=z(D), fc_w=n(D, 4 * D), fc_b=z(4 * D), pr_w=n(4 * D, D, sd=sd), pr_b=z(D))
    return dict(tok=n(V, D), pos=n(S, D), mask=n(D), h=[lay() for _ in range(layers)], lnf_g=z(D) + 1, lnf_b=z(D),
                small_w=z(S, D, SMALL), small_b=z(S, SMALL), big_w=z(D, SIZE[BIG]), big_b=z(SIZE[BIG]), swap_w=z(S, D), swap_b=z(S))


def read(p, tok, hide, key=None, rate=0.0):
    h = jnp.where(hide[..., None], p["mask"], p["tok"][tok]) + p["pos"]
    return encoder(p, h.astype(DS if key is None and rate is None else DT), HEADS, key, rate).astype(jnp.float32)


def value_logp(p, h, code):
    """log P of the true value at every position. code: value number inside its own position"""
    z = jnp.where(FITS, jnp.einsum("bsd,sdv->bsv", h, p["small_w"]) + p["small_b"], -1e9)
    lp = jnp.take_along_axis(jax.nn.log_softmax(z, -1), jnp.minimum(code, SMALL - 1)[..., None], -1)[..., 0]
    big = jax.nn.log_softmax(dense(h[:, BIG], p["big_w"], p["big_b"]), -1)
    return lp.at[:, BIG].set(jnp.take_along_axis(big, code[:, BIG][:, None], -1)[:, 0])


def fill_loss(p, data, idx, key, hp):
    """Step 1, without labels. Some values are hidden and some are replaced by the value of another row.
    The network guesses the true values of both and says which of the visible values were replaced."""
    tok = data["tok"][idx].astype(jnp.int32)
    B, S = tok.shape
    k = jax.random.split(key, 6)
    share = jax.random.uniform(k[0], (B, 1), minval=hp["lo"], maxval=hp["hi"])        # a different share of hidden values in every row
    one, whole = jax.random.uniform(k[1], (B, S)), jax.random.uniform(k[2], (B, len(FEATS)))[:, FIELD]
    u = jnp.where(jax.random.uniform(k[3], (B, 1)) < 0.5, one, whole)                  # half of the rows: single tokens, the others: whole columns
    hide, swap = u < share, u > 1 - hp["swap"]
    shift = jax.random.randint(k[4], (len(FEATS),), 1, B)[FIELD]
    other = tok[(jnp.arange(B)[:, None] + shift) % B, jnp.arange(S)]
    h = read(p, jnp.where(swap, other, tok), hide, k[5], 0.0)
    want = hide | swap
    guess = -(value_logp(p, h, tok - START) * want).sum() / want.sum()
    r = (h * p["swap_w"]).sum(-1) / math.sqrt(h.shape[-1]) + p["swap_b"]
    spot = ((jnp.logaddexp(0.0, r) - r * (swap & (other != tok))) * ~hide).sum() / (~hide).sum()
    return guess + hp["lam"] * spot


def leave_logit(p, h):
    return (h * p["cls_w"]).sum((1, 2)) / h.shape[1] + p["cls_b"]


def leave_loss(n_lab):
    """Step 2, with labels: the first n_lab rows of a batch have a true label, the others the probability given by earlier networks."""
    def loss(p, data, idx, key, hp):
        tok = data["tok"][idx].astype(jnp.int32)
        k = jax.random.split(key, 2)
        hide = (jax.random.uniform(k[0], (len(idx), len(FEATS))) < hp["noise"])[:, FIELD]
        z = leave_logit(p, read(p, tok, hide, k[1], hp["drop"]))
        t = jnp.where(jnp.arange(len(idx)) < n_lab, data["y"][idx].astype(jnp.float32), hp["soft"][idx])
        return (jnp.logaddexp(0.0, z) - z * t).mean()
    return loss


def make_leave_score():
    def f(p, data, idx):
        tok = data["tok"][idx].astype(jnp.int32)
        return leave_logit(p, read(p, tok, jnp.zeros(tok.shape, bool), None, None))
    return jax.pmap(jax.vmap(f, in_axes=(0, None, 0)), in_axes=(0, 0, 0))
'''
CONF='''
SMOKE = bool(int(os.environ.get("SMOKE", "0")))
OUT = Path(os.environ.get("OUT", "/kaggle/working")); OUT.mkdir(exist_ok=True, parents=True)
IN = [Path(p) for p in os.environ.get("IN", "/kaggle/input").split(":")]
T0 = time.time()
clock = lambda: f"{(time.time() - T0) / 60:6.1f} min"


def find(name, part=""):
    hits = sorted(p for root in IN for p in root.rglob(name) if part in str(p))
    assert hits, f"{name} not found"
    return hits[0]


text = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)
train, test = text(find("train.csv", "s6e12")), text(find("test.csv", "s6e12"))
if SMOKE:
    train, test = train.head(3000), test.head(400)
FEATS = [c for c in test.columns if c != "id"]
y = (train["attrition"] == "Yes").to_numpy().astype(np.int32)
n, m = len(train), len(test)
FOLD = np.zeros(n, int)
for k, (_, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y)):
    FOLD[b] = k
print(f"JAX {jax.__version__} | {ND} x {jax.devices()[0].device_kind} | numbers: {DT.__name__}")
print(f"{n:,} train rows, {m:,} test rows, {len(FEATS)} columns, {y.mean():.4f} leave")
assert SMOKE or PLAT != "cpu", "no TPU or GPU in this session"

TOK, FIELD, START, SIZE, V = small_tokens(pd.concat([train[FEATS], test[FEATS]], ignore_index=True), FEATS)
S, BIG, SMALL = TOK.shape[1], int(SIZE.argmax()), int(np.sort(SIZE)[-2])      # BIG: the first part of the income, with many more values than the rest
FITS = np.arange(SMALL) < SIZE[:, None]
DATA = dict(tok=same_on_all(TOK), y=same_on_all(np.r_[y, np.zeros(m, np.int32)]))          # the label of a test row is never read
print(f"{S} tokens per row, {V} different tokens")

BIGGER = PLAT == "tpu"
conf = dict(D=384, LAYERS=8, HEADS=12, ROWS=1024, PEAK=7e-4, M=1, PRE=2.5, LAST=4.6) if BIGGER else dict(D=256, LAYERS=6, HEADS=8, ROWS=1024, PEAK=8e-4, M=5, PRE=3.6, LAST=7.4)
if SMOKE:
    conf = dict(D=32, LAYERS=1, HEADS=2, ROWS=256, PEAK=2e-3, M=int(os.environ.get("M", "5")), PRE=0.01, LAST=0.2)
for k in conf:                                                     # PRE: hours for step 1, LAST: no new training after this hour
    conf[k] = type(conf[k])(os.environ.get(k, conf[k]))
D, LAYERS, HEADS, M = (conf[k] for k in ("D", "LAYERS", "HEADS", "M"))
MAX_EPOCHS = int(os.environ.get("MAX_EPOCHS", "4" if SMOKE else "240"))
print(conf)
'''
PRE='''
styles = [dict(lo=0.10, hi=0.50, swap=0.15, lam=2.0), dict(lo=0.25, hi=0.75, swap=0.15, lam=2.0), dict(lo=0.10, hi=0.50, swap=0.30, lam=2.0), dict(lo=0.10, hi=0.50, swap=0.15, lam=10.0)]
style = [styles[c % len(styles)] for c in range(ND)]              # every chip trains its own network, with its own shares of hidden and replaced values
N, ROWS = n + m, conf["ROWS"]
WARM = 2
rng = np.random.default_rng(int(os.environ.get("SEED", "11")))
nets = [enc_init(np.random.default_rng([c, 5]), V, S, D, LAYERS, HEADS) for c in range(ND)]
print(f"{sum(a.size for a in jax.tree.leaves(nets[0])):,} weights per network")
start = lambda: on_chips(stack_nets([jax.tree.map(np.asarray, adam_init(p)) for p in nets]))
hp = on_chips(stack_nets([dict(key=np.asarray(jax.random.PRNGKey(100 + c)), **{k: np.float32(v) for k, v in s.items()}) for c, s in enumerate(style)]))
fill = make_train(fill_loss, 0.01, True)


def rate(step, total):
    """rises for 2 epochs, then falls along a cosine"""
    q = np.clip((step - WARM * per) / max(1, (total - WARM) * per), 0, 1)
    return np.where(step < WARM * per, (step + 1) / (WARM * per), 0.01 + 0.99 * (1 + np.cos(np.pi * q)) / 2).astype(np.float32) * np.float32(conf["PEAK"])


state, epoch, EPOCHS = start(), 0, None
while EPOCHS is None or epoch < EPOCHS:
    per = N // ROWS                                                # steps per epoch
    b = np.stack([rng.permutation(N)[:per * ROWS].reshape(1, per, ROWS) for _ in range(ND)]).astype(np.int32)
    lr = rate(np.arange(epoch * per, (epoch + 1) * per), EPOCHS or MAX_EPOCHS)
    try:
        state, loss = fill(state, DATA, b, np.broadcast_to(lr, (ND, 1, per)), hp)
        loss, epoch = np.asarray(loss), epoch + 1
    except Exception as e:
        if epoch or ROWS <= 128:
            raise
        print(f"failed with {ROWS} rows per step: {str(e)[:300]}", flush=True)
        ROWS //= 2; state = start(); continue
    if epoch == 1:
        t1 = time.time()
    if epoch == 2:                                                 # the first epoch contains the compilation, the second one gives the speed
        speed = time.time() - t1
        EPOCHS = min(MAX_EPOCHS, max(4, WARM + int((conf["PRE"] * 3600 - (time.time() - T0)) / speed)))
        print(f"{clock()} | {ROWS} rows per step, {speed:.0f} s per epoch, so {EPOCHS} epochs", flush=True)
    if epoch in (1, 2, 5) or epoch % 10 == 0 or epoch == EPOCHS:
        print(f"{clock()} | epoch {epoch:>3} | loss per network {loss[:, 0, -100:].mean(1).round(4).tolist()}", flush=True)
FILLED = jax.tree.map(np.asarray, state["p"])                      # leading axes (chip, 1)
assert all(np.isfinite(a).all() for a in jax.tree.leaves(FILLED))
np.savez_compressed(OUT / "filled_networks.npz", **{jax.tree_util.keystr(k): a.astype(np.float16) for k, a in jax.tree_util.tree_leaves_with_path(FILLED)})
del state
'''
SURPRISE='''
# How surprising is every value, given the rest of the row? Each column is hidden once, for every row of train and test. No labels are used.
NUM = np.zeros(V, np.float32); numeric = []
both = pd.concat([train[FEATS], test[FEATS]], ignore_index=True)
for j in range(S):
    v = pd.to_numeric(both[FEATS[FIELD[j]]], errors="coerce")
    if j == np.where(FIELD == FIELD[j])[0][0] and v.notna().all():             # the first token of a numeric column: its mean value
        u = pd.DataFrame(dict(t=TOK[:, j], v=v)).groupby("t").v.mean(); NUM[u.index.to_numpy()] = u.to_numpy(); numeric.append(j)
VALUE = np.zeros((S, SMALL), np.float32)
for j in range(S):
    VALUE[j, :min(SMALL, SIZE[j])] = NUM[START[j]:START[j] + min(SMALL, SIZE[j])]


def surprise(p, data, idx, hidden):
    tok = data["tok"][idx].astype(jnp.int32)
    h = read(p, tok, jnp.broadcast_to(hidden, tok.shape), None, None)
    z = jnp.where(FITS, jnp.einsum("bsd,sdv->bsv", h, p["small_w"]) + p["small_b"], -1e9)
    mean = (jax.nn.softmax(z, -1) * VALUE).sum(-1)
    big = jax.nn.softmax(dense(h[:, BIG], p["big_w"], p["big_b"]), -1) @ jnp.asarray(NUM[START[BIG]:START[BIG] + SIZE[BIG]])
    return value_logp(p, h, tok - START), mean.at[:, BIG].set(big)


t = time.time()
f = jax.pmap(jax.vmap(surprise, in_axes=(0, None, None, None)), in_axes=(0, 0, 0, 0))
P1, ROWS1 = on_chips(FILLED), 256 if SMOKE else 4096
LOGP, MEAN = np.zeros((n + m, S), np.float32), np.zeros((n + m, S), np.float32)
for j in range(len(FEATS)):
    at = np.where(FIELD == j)[0]; hidden = same_on_all(FIELD == j)
    for s in range(0, n + m, ROWS1):
        idx = np.minimum(np.arange(s, s + ROWS1), n + m - 1); k = min(ROWS1, n + m - s)
        a, b = f(P1, DATA, np.broadcast_to(idx, (ND, ROWS1)), hidden)
        LOGP[s:s + k, at] = np.asarray(a[..., at]).mean((0, 1))[:k]; MEAN[s:s + k, at] = np.asarray(b[..., at]).mean((0, 1))[:k]
np.savez(OUT / "surprise.npz", logp=LOGP.astype(np.float16), mean=MEAN[:, numeric].astype(np.float32), numeric=np.array(numeric), field=FIELD, columns=np.array(FEATS))
print(f"{clock()} | surprise of all values: {(time.time() - t) / 60:.1f} min | log P per row: train {LOGP[:n].sum(1).mean():.3f}, test {LOGP[n:].sum(1).mean():.3f}", flush=True)
del P1
'''
TUNE='''
HALF = np.log(y.mean() / (1 - y.mean()))
TRAIN2, SCORE2 = {}, make_leave_score()


def tune(columns, epochs, soft=None, tag=""):
    """columns: list of dict(fold, seed, lr, drop, noise). Every chip trains all of them, starting from its own filled-in network.
    soft: dict fold -> probability for every row (used for the rows of that fold and of the test file). Returns logits (chip, column, rows of the fold + test)."""
    out = []
    for i in range(0, len(columns), M):
        part = columns[i:i + M]; part = part + columns[:M - len(part)]                    # fill the last group
        idx, lr, hp = [], [], []
        for c in range(ND):
            for q in part:
                g = np.random.default_rng([q["seed"], q["fold"], c, 3]); rows = np.where(FOLD != q["fold"])[0]
                if soft is None:
                    lab, b = TUNE_ROWS, batches(g, rows, TUNE_ROWS, epochs)
                else:
                    free = np.r_[np.where(FOLD == q["fold"])[0], n + np.arange(m)]
                    lab = int(round(TUNE_ROWS * len(rows) / (len(rows) + len(free)))) // 8 * 8
                    b = batches(g, rows, lab, epochs); f = batches(g, free, TUNE_ROWS - lab, epochs + 1)
                    b = np.concatenate([b, f[:len(b)]], 1); assert b.shape[1] == TUNE_ROWS
                b = b[:len(b) // PARTS * PARTS]; idx.append(b); lr.append(one_cycle(q["lr"], len(b)))
                hp.append(dict(key=np.asarray(jax.random.PRNGKey(1000 * q["seed"] + 10 * c + q["fold"])), drop=np.float32(q["drop"]), noise=np.float32(q["noise"]),
                               soft=(np.zeros(n + m) if soft is None else soft[q["fold"]]).astype(np.float32)))
        if lab not in TRAIN2:
            TRAIN2[lab] = make_train(leave_loss(lab), 0.01, True)
        shape = lambda z: np.stack(z).reshape(ND, M, *z[0].shape)
        body = {k: v for k, v in FILLED.items() if k not in ("small_w", "small_b", "big_w", "big_b", "swap_w", "swap_b")}
        p = jax.tree.map(lambda a: np.broadcast_to(a, (ND, M, *a.shape[2:])).copy(), body)
        p["cls_w"], p["cls_b"] = np.zeros((ND, M, S, D), np.float32), np.full((ND, M), HALF, np.float32)
        z = jax.tree.map(np.zeros_like, p)
        st = on_chips(dict(p=p, m=z, v=z, t=np.zeros((ND, M), np.int32)))
        st = fit(TRAIN2[lab], st, DATA, shape(idx), shape(lr), on_chips(stack_nets(hp)), f"{tag} {i // M + 1}/{-(-len(columns) // M)}", len(idx[0]) // PARTS, PARTS)
        size = max(np.bincount(FOLD)); size += m
        rows = [np.r_[np.where(FOLD == q["fold"])[0], n + np.arange(m)] for q in part]
        grid = np.stack([np.r_[r, np.repeat(r[-1:], size - len(r))] for r in rows]).astype(np.int32)
        got = []
        for s in range(0, size, SCORE_ROWS):
            g = grid[:, s:s + SCORE_ROWS]; short = SCORE_ROWS - g.shape[1]
            g = np.concatenate([g, np.repeat(g[:, -1:], short, 1)], 1) if short else g
            got.append(np.asarray(SCORE2(st["p"], DATA, np.broadcast_to(g, (ND, *g.shape))))[:, :, :SCORE_ROWS - short])
        out.append(np.concatenate(got, 2)); del st
    return np.concatenate(out, 1)[:, :len(columns)]


def one_cycle(peak, total, up=0.05):
    a = max(1, int(up * total))
    cos = lambda lo, hi, k, N: hi + (lo - hi) * (1 + np.cos(np.pi * np.arange(k) / N)) / 2
    return np.r_[cos(peak / 25, peak, a, a), cos(peak, peak / 1e3, total - a, total - a)].astype(np.float32)


TUNE_ROWS, SCORE_ROWS, PARTS = (128, 256, 2) if SMOKE else (256, 1024, 4)
ROW = {f: np.where(FOLD == f)[0] for f in range(5)}
recipes = [dict(lr=1e-4, drop=0.1, noise=0.0), dict(lr=2e-4, drop=0.1, noise=0.0), dict(lr=4e-4, drop=0.1, noise=0.0), dict(lr=2e-4, drop=0.1, noise=0.15), dict(lr=2e-4, drop=0.0, noise=0.0)]
t = time.time()
got = tune([dict(fold=0, seed=900, **r) for r in recipes], 1 if SMOKE else 4, tag="recipes")
minutes = (time.time() - t) / 60
a = np.array([[auc(y[ROW[0]], got[c, r, :len(ROW[0])]) for r in range(len(recipes))] for c in range(ND)])
print(pd.DataFrame([dict(**r, mean=a[:, i].mean(), **{f"net {c}": a[c, i] for c in range(ND)}) for i, r in enumerate(recipes)]).to_string(index=False, float_format=lambda v: f"{v:.6f}"))
RECIPE = recipes[int(a.mean(0).argmax())]
print("recipe used for all folds:", RECIPE, f"| {minutes:.1f} min for {len(recipes)} trainings per chip")
'''
PROD='''
EP = 1 if SMOKE else 4
KEEP, TEST5, ROUND = [], [], []                                    # one entry per network that finished all folds


def finish(got, seeds, name):
    """got (chip, seeds * 5 folds, rows) -> hidden-fold logits (n,) and test logits per fold (5, m)"""
    for c in range(ND):
        for s in range(len(seeds)):
            o, t5 = np.zeros(n, np.float32), np.zeros((5, m), np.float32)
            for f in range(5):
                g = got[c, 5 * s + f]; o[ROW[f]] = g[:len(ROW[f])]; t5[f] = g[len(ROW[f]):len(ROW[f]) + m]
            KEEP.append(o); TEST5.append(t5); ROUND.append(name)
            print(f"   {name}, network {c}, seed {seeds[s]}: AUC {auc(y, o):.6f}", flush=True)
    q = [i for i, r in enumerate(ROUND) if r == name]
    print(f"{clock()} | {name}: mean of {len(q)}: AUC {auc(y, np.mean([KEEP[i] for i in q], 0)):.6f} | all {len(KEEP)}: {auc(y, np.mean(KEEP, 0)):.6f}", flush=True)
    np.savez(OUT / "encoder.npz", oof=np.stack(KEEP), test=np.stack([t.mean(0) for t in TEST5]), round=np.array(ROUND),
             test_by_fold=np.mean([TEST5[i] for i, r in enumerate(ROUND) if r == "labels"], 0).astype(np.float32))


for s in (1, 2):
    finish(tune([dict(fold=f, seed=s, **RECIPE) for f in range(5)], EP, tag=f"labels, seed {s}"), [s], "labels")

# the mean of the first networks gives a probability to the rows without a label: the hidden fold and the test file
base, sig = [i for i, r in enumerate(ROUND) if r == "labels"], lambda z: 1 / (1 + np.exp(-z))
SOFT = {}
for f in range(5):
    q = np.zeros(n + m)
    q[ROW[f]] = sig(np.mean([KEEP[i][ROW[f]] for i in base], 0)); q[n:] = sig(np.mean([TEST5[i][f] for i in base], 0))
    SOFT[f] = q                                                    # networks that never saw the labels of fold f
took = 0
for s in range(11, 31):
    if (time.time() - T0 + 1.05 * took) / 3600 > conf["LAST"]:
        print("time is up"); break
    t = time.time()
    finish(tune([dict(fold=f, seed=s, **RECIPE) for f in range(5)], EP, SOFT, tag=f"labels + soft, seed {s}"), [s], "soft")
    took = time.time() - t
    if SMOKE and s == 12:
        break
'''
END='''
for name in dict.fromkeys(ROUND):
    q = [i for i, r in enumerate(ROUND) if r == name]
    one = [auc(y, KEEP[i]) for i in q]; s = np.mean([KEEP[i] for i in q], 0)
    print(f"{name:<8} {len(q)} networks | single {np.mean(one):.6f} (from {min(one):.6f} to {max(one):.6f}) | mean {auc(y, s):.6f} | per fold {[round(auc(y[ROW[f]], s[ROW[f]]), 5) for f in range(5)]}")
print(f"finished after {clock()}")
'''
