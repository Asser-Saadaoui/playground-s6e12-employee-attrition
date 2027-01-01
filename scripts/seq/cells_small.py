SETUP='''
SMOKE = bool(int(os.environ.get("SMOKE", "0")))
OUT = Path(os.environ.get("OUT", "/kaggle/working")); OUT.mkdir(exist_ok=True, parents=True)
IN = [Path(p) for p in os.environ.get("IN", "/kaggle/input").split(":")]
T0 = time.time()
HOURS = float(os.environ.get("HOURS", "8.3"))                     # no new networks after this time
HOURS_SMALL = float(os.environ.get("HOURS_SMALL", "3.2"))         # the small networks may use this much of it
ORDER0 = int(os.environ.get("ORDER0", "0"))                       # number of the first column order
clock = lambda: f"{(time.time() - T0) / 60:6.1f} min"


def find(name, part=""):
    hits = sorted(p for root in IN for p in root.rglob(name) if part in str(p))
    assert hits, f"{name} not found"
    return hits[0]


text = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)
train, test = text(find("train.csv", "s6e12")), text(find("test.csv", "s6e12"))
if SMOKE:
    train, test = train.head(1500), test.head(200)
FEATS = [c for c in test.columns if c != "id"]
y = (train["attrition"] == "Yes").to_numpy().astype(np.int32)
n, m = len(train), len(test)
FOLD = np.zeros(n, int)
for k, (_, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y)):
    FOLD[b] = k
print(f"JAX {jax.__version__} | {ND} x {jax.devices()[0].device_kind} | numbers: {DT.__name__}")
print(f"{n:,} train rows, {m:,} test rows, {len(FEATS)} columns, {y.mean():.4f} leave")
assert SMOKE or PLAT != "cpu", "no TPU or GPU in this session"
'''
TOK='''
TOK, FIELD, START, SIZE, V = small_tokens(pd.concat([train[FEATS], test[FEATS]], ignore_index=True), FEATS)
S = TOK.shape[1]
ALLOWED = np.zeros((S, V), bool)
for j in range(S):
    ALLOWED[j, START[j]:START[j] + SIZE[j]] = True
DATA = same_on_all(TOK), same_on_all(np.r_[y, np.zeros(m, np.int32)])        # the label slot of the test rows is never read as a label
DATA = dict(tok=DATA[0], y=DATA[1])
print(f"{S} tokens per row, {V} different tokens | first row: {TOK[0].tolist()}")


def reading_order(number):
    """A fixed order of the 27 columns; the tokens of one column stay together."""
    p = np.random.default_rng(1000 + number).permutation(len(FEATS))
    return np.concatenate([np.where(FIELD == j)[0] for j in p])


def one_cycle(peak, total, up=0.05):
    a = max(1, int(up * total))
    cos = lambda lo, hi, k, N: hi + (lo - hi) * (1 + np.cos(np.pi * np.arange(k) / N)) / 2
    return np.r_[cos(peak / 25, peak, a, a), cos(peak, peak / 25e4, total - a, total - a)].astype(np.float32)


ARMS = dict(                                                       # what differs between the recipes
    base=dict(kind="labelled", epochs=10, every=0),
    long=dict(kind="labelled", epochs=20, every=0),
    every=dict(kind="labelled", epochs=10, every=1),
    unknown=dict(kind="unknown", epochs=10, every=0),
    semi=dict(kind="semi", epochs=10, every=0))
PARTS = 5 if SMOKE else 20                                         # a training run is cut into this many equal parts
WIDTH, LAYERS, BATCH, PEAK, WD = (32, 1, 128, 2e-3, 0.01) if SMOKE else (192, 4, 1024, 2e-3, 0.01)
PER_CHIP = {k: 1 if SMOKE else 2 if ND >= 8 else 4 if v["kind"] == "labelled" else 2 for k, v in ARMS.items()}
SCORE, TRAIN, CHECKED = make_small_score(), {}, []


def run_round(arm, jobs, tag):
    """jobs: ND * M pairs (fold, order number); networks on one chip share the fold. Returns scores of the hidden fold and of the test rows."""
    a = ARMS[arm]; M = len(jobs) // ND; epochs = 1 if SMOKE else a["epochs"]
    extra = 0
    idx, lr, hp, params = [], [], [], []
    for fold, number in jobs:
        rng = np.random.default_rng([number, fold, 7])
        rows = np.where(FOLD != fold)[0]
        b = batches(rng, rows, BATCH, epochs)
        if a["kind"] != "labelled":                                # rows of the hidden fold and of test, without their label
            free = np.r_[np.where(FOLD == fold)[0], n + np.arange(m)]
            extra = len(free) // (len(rows) // BATCH) // 16 * 16
            u = np.concatenate([rng.permutation(free) for _ in range(len(b) * extra // len(free) + 1)])[:len(b) * extra]
            b = np.concatenate([b, u.reshape(len(b), extra).astype(np.int32)], 1)
        b = b[:len(b) // PARTS * PARTS]
        o = reading_order(number)
        base = y[rows].mean()
        idx.append(b); lr.append(one_cycle(PEAK, len(b)))
        hp.append(dict(key=np.asarray(jax.random.PRNGKey(10 * number + fold)), drop=np.float32(0.1), order=o.astype(np.int32), allowed=ALLOWED[o],
                       log_no=np.float32(np.log(1 - base)), log_yes=np.float32(np.log(base)), w=np.float32(1), every=np.float32(a["every"])))
        params.append(small_init(rng, V, S, WIDTH, LAYERS))
    if (a["kind"], extra) not in TRAIN:
        TRAIN[a["kind"], extra] = make_train(small_loss(a["kind"], BATCH), WD, True)
    shape = lambda z: np.stack(z).reshape(ND, M, *z[0].shape)
    hp = on_chips(stack_nets(hp))
    state = on_chips(stack_nets([jax.tree.map(np.asarray, adam_init(p)) for p in params]))
    state = fit(TRAIN[a["kind"], extra], state, DATA, shape(idx), shape(lr), hp, tag, len(idx[0]) // PARTS, 5)
    folds = [jobs[c * M][0] for c in range(ND)]
    t = time.time()
    val = score_rows(SCORE, state["p"], DATA, [np.where(FOLD == f)[0] for f in folds], hp, 256 if SMOKE else 4096)
    tst = score_rows(SCORE, state["p"], DATA, [n + np.arange(m)] * ND, hp, 256 if SMOKE else 4096)
    print(f"{clock()} | {tag} | scored in {(time.time() - t) / 60:.1f} min", flush=True)
    if not CHECKED:                                                # the same rows with exact matrix products
        CHECKED.append(1)
        with jax.default_matmul_precision("highest"):
            exact = score_rows(make_small_score(), state["p"], DATA, [np.where(FOLD == f)[0][:256] for f in folds], hp, 256)[0]
        d = exact - val[0][:, :, :256]
        print(f"rounding error of the scores: {np.abs(d).mean():.4f} (scores have a spread of {exact.std():.2f})", flush=True)
    return folds, val, tst
'''
ARMSRUN='''
TEST_FOLD, table, kept = 0, [], {}
val0 = np.where(FOLD == TEST_FOLD)[0]


def test_recipe(arm):
    while PER_CHIP[arm]:
        M, t, got = PER_CHIP[arm], time.time(), []
        need = 2 if SMOKE else 16
        orders = [900 + i for i in range(max(need, ND * M))]       # the same 16 orders for every recipe, none of them used later
        try:
            for i in range(0, len(orders), ND * M):
                _, val, _ = run_round(arm, [(TEST_FOLD, o) for o in orders[i:i + ND * M]], f"{arm} {i // (ND * M) + 1}")
                got.append(val[0].reshape(ND * M, -1)[:, :len(val0)])
        except Exception as e:
            print(f"{arm} failed with {M} networks per chip: {str(e)[:300]}", flush=True)
            PER_CHIP[arm] = M // 2
            continue
        got = np.concatenate(got)[:need]
        kept[arm] = got
        one = [auc(y[val0], g) for g in got]
        table.append(dict(recipe=arm, networks=len(got), single=np.mean(one), spread=np.std(one), mean_of_4=np.mean([auc(y[val0], got[i::len(got) // 4 or 1].mean(0)) for i in range(max(1, len(got) // 4))]),
                          mean_of_all=auc(y[val0], got.mean(0)), minutes=(time.time() - t) / 60, chip_minutes=(time.time() - t) / 60 * ND / len(orders)))
        print(pd.DataFrame(table).to_string(index=False, float_format=lambda v: f"{v:.6f}"), flush=True)
        return


for arm in list(ARMS):
    test_recipe(arm)
r = {x["recipe"]: x["mean_of_all"] for x in table}
kind = max((k for k in ("base", "unknown", "semi") if k in r), key=r.get)
mix = dict(kind=ARMS[kind]["kind"], epochs=20 if r.get("long", 0) > r["base"] else 10, every=int(r.get("every", 0) > r["base"]))
if mix not in ARMS.values():                                       # what helped alone, together
    ARMS["together"] = mix; PER_CHIP["together"] = PER_CHIP[kind]
    print("together:", mix); test_recipe("together")
np.savez_compressed(OUT / "recipes_fold0.npz", rows=val0, **{k: v.astype(np.float32) for k, v in kept.items()})
'''
PROD='''
scores = {r["recipe"]: r["mean_of_all"] for r in table}
BEST = os.environ.get("ARM") or max(scores, key=scores.get)
print("recipe used for all folds:", BEST, {k: round(v, 6) for k, v in scores.items()})
M = PER_CHIP[BEST]
print(ARMS[BEST], "|", M, "networks per chip")
GROUPS = 1 if SMOKE else int(os.environ.get("GROUPS", "0")) or 80 // M
blocks = [(f, [ORDER0 + g * M + i for i in range(M)]) for g in range(GROUPS) for f in range(5)]
K = GROUPS * M
OOF, TST, DONE = np.full((K, n), np.nan, np.float32), np.zeros((K, m), np.float32), np.zeros((K, 5), bool)
BY_OOF, BY_TST, BY_N = np.zeros((n, S), np.float32), np.zeros((m, S), np.float32), np.zeros(5, int)


def save():
    full = DONE.all(1)
    np.savez(OUT / "small_networks.npz", oof=OOF[full], test=TST[full] / 5, order=np.where(full)[0] + ORDER0, recipe=BEST)
    if BY_N.min():
        np.savez(OUT / "small_networks_by_token.npz", oof=(BY_OOF / BY_N[FOLD][:, None]).astype(np.float16), test=(BY_TST / BY_N.sum()).astype(np.float16), field=FIELD, columns=np.array(FEATS))


longest = 0
for r in range(0, len(blocks), ND):
    if (time.time() - T0 + 1.1 * longest) / 3600 > HOURS_SMALL:
        print("time is up"); break
    t, part = time.time(), blocks[r:r + ND]
    part = part + blocks[:ND - len(part)]                          # fill the last round
    try:
        folds, val, tst = run_round(BEST, [(f, o) for f, group in part for o in group], f"round {r // ND + 1}/{-(-len(blocks) // ND)}")
    except Exception:
        traceback.print_exc(); break
    for c, (f, group) in enumerate(part):
        rows = np.where(FOLD == f)[0]
        for i, o in enumerate(group):
            k = o - ORDER0
            if DONE[k, f]:
                continue
            OOF[k, rows], DONE[k, f] = val[0][c, i, :len(rows)], True
            TST[k] += tst[0][c, i]
            BY_OOF[rows] += val[1][c, i, :len(rows)]; BY_TST += tst[1][c, i]; BY_N[f] += 1
    full = DONE.all(1)
    longest = max(longest, time.time() - t)
    if full.any():
        print(f"{clock()} | {full.sum()} orders finished | best single {max(auc(y, OOF[k]) for k in np.where(full)[0][-8:]):.6f} | mean of all {auc(y, OOF[full].mean(0)):.6f}", flush=True)
        save()
'''
END='''
full = np.where(DONE.all(1))[0]
single = [auc(y, OOF[k]) for k in full]
print(f"{len(full)} orders | single network: mean {np.mean(single):.6f}, lowest {min(single):.6f}, highest {max(single):.6f}")
for k in [1, 2, 4, 8, 16, 32, 64, 128]:
    if k <= len(full):
        parts = [full[i:i + k] for i in range(0, len(full) - k + 1, k)]
        print(f"mean of {k:>3} networks: AUC {np.mean([auc(y, OOF[p].mean(0)) for p in parts]):.6f}")
s = OOF[full].mean(0)
print("all networks:", round(auc(y, s), 6), "| per fold:", [round(auc(y[FOLD == f], s[FOLD == f]), 5) for f in range(5)])
save()
print(f"finished after {clock()}")
'''
