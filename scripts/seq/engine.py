def adam_init(p):
    z = lambda: jax.tree.map(jnp.zeros_like, p)
    return dict(p=p, m=z(), v=z(), t=jnp.zeros((), jnp.int32))


def make_train(loss_fn, wd, shared_data):
    """Many training steps for many networks: vmap over the networks of one chip, pmap over the chips."""
    def steps(state, data, idx, lr, hp):
        def step(s, x):
            i, r = x
            key = jax.random.fold_in(hp["key"], s["t"])
            loss, g = jax.value_and_grad(lambda q: loss_fn(q, data, i, key, hp) * SCALE)(s["p"])
            t = s["t"] + 1
            p, m, v = adamw(s["p"], s["m"], s["v"], g, t.astype(jnp.float32), r, wd=wd)
            return dict(p=p, m=m, v=v, t=t), loss / SCALE
        return lax.scan(step, state, (idx, lr))
    f = jax.vmap(steps, in_axes=(0, None if shared_data else 0, 0, 0, 0))
    return jax.pmap(f, in_axes=(0, 0, 0, 0, 0), donate_argnums=(0,))


def stack_nets(items):
    """list of ND * M trees -> one tree with leading axes (ND, M)"""
    M = len(items) // ND
    return jax.tree.map(lambda *a: np.stack(a).reshape(ND, M, *np.shape(a[0])), *items)


def on_chips(tree):
    return jax.pmap(lambda x: x)(tree)


def same_on_all(x):
    return on_chips(np.broadcast_to(x, (ND, *x.shape)))


def batches(rng, rows, batch, epochs):
    per = len(rows) // batch
    return np.concatenate([rng.permutation(rows)[:per * batch].reshape(per, batch) for _ in range(epochs)]).astype(np.int32)


def fit(train, state, data, idx, lr, hp, tag, chunk, log_every=1):
    """idx (ND, M, steps, batch), lr (ND, M, steps). Prints loss and speed."""
    total, t0, s, k = idx.shape[2] // chunk * chunk, time.time(), 0, 0
    while s < total:
        e = s + chunk                                              # total is a multiple of chunk, so nothing is compiled twice
        state, loss = train(state, data, idx[:, :, s:e], lr[:, :, s:e], hp)
        loss = np.asarray(loss)
        if k == 0:
            t1, s1 = time.time(), e                                # the first chunk contains the compilation
        s, k = e, k + 1
        if k % log_every == 0 or s == total:
            speed = (time.time() - t1) / max(1, s - s1)
            print(f"{clock()} | {tag} | step {s:>6}/{total} | loss {loss[..., -50:].mean():.4f} | {1000 * speed:.0f} ms per step"
                  f" | {(total - s) * speed / 60:.1f} min left", flush=True)
    print(f"{clock()} | {tag} | trained in {(time.time() - t0) / 60:.1f} min", flush=True)
    return state


def auc(y, s):
    r = pd.Series(s).rank().to_numpy()
    p = y.sum()
    return (r[y == 1].sum() - p * (p + 1) / 2) / (p * (len(y) - p))


# ---------- small networks: 39 tokens per row, trained from scratch ----------
def small_tokens(frame, feats):
    """Floats become two tokens (integer part, first decimal), income three digits + rest, everything else one."""
    cols, field = [], []
    for j, c in enumerate(feats):
        s = frame[c]
        if c == "monthly_income":
            v = s.astype(np.int64).to_numpy()
            big = v >= 10000
            parts = [np.where(big, v // 100, v // 10) + 100000 * big, np.where(big, v % 100, v % 10) + 1000 * big]
        elif s.str.contains(".", regex=False).all():
            v = np.round(s.astype(float).to_numpy() * 10).astype(np.int64)
            parts = [v // 10, v % 10]
        else:
            parts = [pd.factorize(s, sort=True)[0]]
        for p in parts:
            cols.append(np.unique(p, return_inverse=True)[1].astype(np.int64))
            field.append(j)
    sizes = np.array([c.max() + 1 for c in cols])
    start = np.r_[3, 3 + np.cumsum(sizes)[:-1]]                    # ids 0, 1, 2 = label No, Yes, unknown
    return np.stack([c + o for c, o in zip(cols, start)], 1).astype(np.int16), np.array(field), start, sizes, int(3 + sizes.sum())


def small_init(rng, V, S, D, layers):
    n = lambda *s, sd=0.02: rng.normal(0, sd, s).astype(np.float32)
    z = lambda *s: np.zeros(s, np.float32)
    lay = lambda: dict(ln1_g=z(D) + 1, ln1_b=z(D), att_w=n(D, 3 * D), att_b=z(3 * D), out_w=n(D, D, sd=0.02 / math.sqrt(2 * layers)), out_b=z(D),
                       ln2_g=z(D) + 1, ln2_b=z(D), fc_w=n(D, 4 * D), fc_b=z(4 * D), pr_w=n(4 * D, D, sd=0.02 / math.sqrt(2 * layers)), pr_b=z(D))
    return dict(tok=n(V, D), pos=n(S, D), lab=n(3, D), h=[lay() for _ in range(layers)], lnf_g=z(D) + 1, lnf_b=z(D), head_w=n(D, V), head_b=z(V))


def small_ll(p, tok, label, hp, key=None):
    """log P(tokens | label), one value per token. tok (B, S) in reading order, label (B,)"""
    inp = jnp.concatenate([label[:, None].astype(jnp.int32), tok[:, :-1]], 1)
    h = (p["tok"][inp] + p["pos"] + hp["every"] * p["lab"][label][:, None]).astype(DS if key is None else DT)      # the label can also be given at every position
    h = transformer(p, h, p["pos"].shape[1] // 32, key, hp["drop"], approx=False, drop_embed=False)
    z = dense(h.astype(jnp.float32), p["head_w"], p["head_b"])
    z = jnp.where(hp["allowed"], z, -1e9)                          # each position may only produce its own column's values
    return jnp.take_along_axis(jax.nn.log_softmax(z, -1), tok[..., None], -1)[..., 0]


def small_loss(kind, n_lab):
    def loss(p, data, idx, key, hp):
        tok = data["tok"][idx].astype(jnp.int32)[:, hp["order"]]
        y = data["y"][idx]
        if kind == "labelled":
            return -small_ll(p, tok, y, hp, key).mean()
        if kind == "unknown":                                      # rows without a label carry the third label token
            y = jnp.where(jnp.arange(len(idx)) < n_lab, y, 2)
            return -small_ll(p, tok, y, hp, key).mean()
        a, u = tok[:n_lab], tok[n_lab:]                            # rows without a label: log of P(No)P(row|No) + P(Yes)P(row|Yes)
        both = jnp.concatenate([a, u, u])
        lab = jnp.concatenate([y[:n_lab], jnp.zeros(len(u), y.dtype), jnp.ones(len(u), y.dtype)])
        ll = small_ll(p, both, lab, hp, key).sum(1)
        l0, l1 = ll[n_lab:n_lab + len(u)] + hp["log_no"], ll[n_lab + len(u):] + hp["log_yes"]
        s = tok.shape[1]
        return -(ll[:n_lab].sum() + hp["w"] * jnp.logaddexp(l0, l1).sum()) / (s * (n_lab + hp["w"] * len(u)))
    return loss


def make_small_score():
    def f(p, data, idx, hp):
        tok = data["tok"][idx].astype(jnp.int32)[:, hp["order"]]
        one = jnp.ones(len(idx), jnp.int32)
        d = small_ll(p, tok, one, hp) - small_ll(p, tok, 0 * one, hp)
        return d.sum(1), jnp.zeros_like(d).at[:, hp["order"]].set(d)       # total, and per token in the original column order
    return jax.pmap(jax.vmap(f, in_axes=(0, None, None, 0)), in_axes=(0, 0, 0, 0))


# ---------- GPT-2 ----------
def pack(table, codes, order, width, eos):
    """codes (N, 28) of (column, value) pairs -> token ids in reading order, padded with the end token. order (28,) or (N, 28)"""
    N = len(codes)
    ids, at, rows = np.full((N, width), eos, np.int16), np.zeros(N, np.int64), np.arange(N)
    for k in range(codes.shape[1]):
        t = table[codes[rows, order[:, k]] if np.ndim(order) == 2 else codes[:, order[k]]]
        ln = (t >= 0).sum(1)
        for w in range(int(ln.max())):
            q = ln > w
            ids[rows[q], at[q] + w] = t[q, w]
        at += ln
    assert at.max() < width
    return ids


def gpt2_logp(p, ids, hp, key=None):
    """log P of every next token (B, L - 1); padding counts as 0"""
    inp, tgt = ids[:, :-1], ids[:, 1:]
    keep = jnp.cumsum(ids == hp["eos"], 1)[:, 1:] <= 1             # one end token is part of the row
    h = (p["wte"][inp] + p["wpe"][:inp.shape[1]]).astype(DS if key is None else DT)
    h = transformer(p, h, p["wte"].shape[1] // 64, key, hp["drop"])
    z = h.astype(jnp.float32) @ p["wte"].T
    return jnp.where(keep, jnp.take_along_axis(jax.nn.log_softmax(z, -1), tgt[..., None], -1)[..., 0], 0.0), keep


def gpt2_loss(p, data, idx, key, hp):
    lp, keep = gpt2_logp(p, data["ids"][idx].astype(jnp.int32), hp, key)
    return -lp.sum() / keep.sum()


def make_gpt2_score():
    def f(p, data, idx, hp):
        ids = data["ids"][idx].astype(jnp.int32)
        d = gpt2_logp(p, ids.at[:, 1].set(hp["yes"]), hp)[0] - gpt2_logp(p, ids.at[:, 1].set(hp["no"]), hp)[0]
        col = jnp.where(ids == hp["eos"], 28, jnp.cumsum(ids >= hp["name0"], 1) - 1)[:, 1:]        # which column of the reading order a token belongs to
        by = jnp.einsum("bl,blk->bk", d, jax.nn.one_hot(col, 29))
        by = by.at[:, 0].set(0.0)
        return by.sum(1), by
    return jax.pmap(jax.vmap(f, in_axes=(0, 0, None, 0)), in_axes=(0, 0, 0, 0))


def score_rows(score, params, data, rows, hp, batch):
    """rows: list with one row array per chip. Returns total (ND, M, n) and per-column evidence summed over... each chip separately"""
    n = max(map(len, rows))
    grid = np.stack([np.r_[r, np.repeat(r[-1:], n - len(r))] for r in rows]).astype(np.int32)
    tot, by = [], []
    for i in range(0, n, batch):
        b = grid[:, i:i + batch]
        short = batch - b.shape[1]
        if short:
            b = np.concatenate([b, np.repeat(b[:, -1:], short, 1)], 1)
        a, c = score(params, data, b, hp)
        tot.append(np.asarray(a)[:, :, :batch - short]); by.append(np.asarray(c, np.float16)[:, :, :batch - short])
    return np.concatenate(tot, 2), np.concatenate(by, 2)
