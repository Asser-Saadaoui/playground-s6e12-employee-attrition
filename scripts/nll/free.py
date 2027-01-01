"""Label-free network on this PC: learns P(row) from all 1,000,000 rows (train + test), never sees a label. Weak columns first, strong ones last.
Saves for every row and token: surprise = -log P(token | tokens before it), and the expected whole part of every numeric column."""
import sys, os, re
W_, L_, B_, EP = 96, 2, 256, float(sys.argv[1]); os.environ["SMOKE"] = "1"; os.environ["OUT"] = "smoke"; os.environ["IN"] = "../data"
s = open('../seq/run_small.py').read(); i = s.index('ARMS = dict('); s = s[:i].replace('train, test = train.head(1500), test.head(200)', 'pass'); exec(compile(s, 'setup', 'exec'))
AUCS = {'engagement_score': 9, 'burnout_score': 8, 'overtime_hours_per_week': 7, 'manager_support_score': 6, 'work_life_balance_score': 5, 'work_mode': 4, 'perceived_ai_job_risk': 3, 'commute_minutes': 2, 'monthly_income': 1}
seq = sorted(range(27), key=lambda j: AUCS.get(FEATS[j], 0)); order = np.concatenate([np.where(FIELD == j)[0] for j in seq]); print([FEATS[j] for j in seq][-10:], flush=True)
rng = np.random.default_rng(3); p = small_init(rng, V, S, W_, L_); hp = dict(order=order.astype(np.int32), allowed=ALLOWED[order], drop=np.float32(0.05), every=np.float32(0)); T_all = TOK.astype(np.int32)
def loss_fn(q, tok, key): return -small_ll(q, tok[:, hp["order"]], jnp.full(len(tok), 2), hp, key).mean()
steps = int(EP * (n + m) / B_); lr = one_cycle(2e-3, steps)
@jax.jit
def step(s, tok, r):
    key = jax.random.fold_in(jax.random.PRNGKey(0), s["t"]); l, g = jax.value_and_grad(loss_fn)(s["p"], tok, key); t = s["t"] + 1; a, b, c = adamw(s["p"], s["m"], s["v"], g, t.astype(jnp.float32), r, wd=0.01); return dict(p=a, m=b, v=c, t=t), l
state = adam_init(jax.tree.map(jnp.asarray, p)); t0 = time.time(); logs = []; perm = np.concatenate([rng.permutation(n + m) for _ in range(int(np.ceil(EP)))])
for k in range(steps):
    state, l = step(state, T_all[perm[k * B_:(k + 1) * B_]], lr[k]); logs.append(l)
    if k in (20, 200) or k % 1500 == 1499 or k == steps - 1: print(f"step {k + 1}/{steps} | loss {np.mean([float(v) for v in logs[-300:]]):.4f} | {1000 * (time.time() - t0) / (k + 1):.0f} ms per step | {(steps - k) * (time.time() - t0) / (k + 1) / 60:.0f} min left", flush=True)
# numeric value of every token id (whole parts and one-token numbers), for the expected value
num = np.zeros(V, np.float32); isnum = np.zeros(S, bool); both = pd.concat([train[FEATS], test[FEATS]], ignore_index=True)
for j in range(S):
    c = both[FEATS[FIELD[j]]]; firsttok = j == np.where(FIELD == FIELD[j])[0][0]
    if FEATS[FIELD[j]] == "monthly_income" or not firsttok: continue
    v = pd.to_numeric(c, errors="coerce")
    if v.isna().any(): continue
    u = pd.DataFrame(dict(t=TOK[:, j], v=np.floor(v))).drop_duplicates("t"); num[u.t] = u.v; isnum[j] = True
@jax.jit
def score(q, tok):
    x = tok[:, hp["order"]]; lab = jnp.full(len(tok), 2); inp = jnp.concatenate([lab[:, None], x[:, :-1]], 1); h = transformer(q, q["tok"][inp] + q["pos"], S // 32, None, 0.0, approx=False, drop_embed=False); z = jnp.where(hp["allowed"], dense(h, q["head_w"], q["head_b"]), -1e9); lp = jax.nn.log_softmax(z, -1)
    return -jnp.take_along_axis(lp, x[..., None], -1)[..., 0], jnp.exp(lp) @ jnp.asarray(num)
NLL, EXP = np.zeros((n + m, S), np.float16), np.zeros((n + m, S), np.float32)
for i in range(0, n + m, 2048): a, b = score(state["p"], T_all[i:i + 2048]); NLL[i:i + 2048, order], EXP[i:i + 2048, order] = a, b
np.savez("free_pc.npz", nll=NLL, exp=EXP[:, isnum].astype(np.float32), isnum=isnum, field=FIELD, columns=np.array(FEATS)); print("surprise per row: train %.4f test %.4f" % (NLL[:n].astype(np.float32).sum(1).mean(), NLL[n:].astype(np.float32).sum(1).mean()), "| done after %.0f min" % ((time.time() - t0) / 60))
