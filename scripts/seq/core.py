import glob, json, math, os, re, time
import numpy as np, pandas as pd
import jax, jax.numpy as jnp
from jax import lax

jax.config.update("jax_default_prng_impl", "rbg")                 # fast random bits for dropout
PLAT, ND = jax.devices()[0].platform, jax.local_device_count()
DT = {"tpu": jnp.bfloat16, "gpu": jnp.float16, "cuda": jnp.float16}.get(PLAT, jnp.float32)
SCALE = 2.0 ** 13 if DT == jnp.float16 else 1.0                   # loss scaling is only needed for float16
DS = jnp.float32 if PLAT == "tpu" else DT                          # scoring: bfloat16 would round the scores too much


def layer_norm(x, g, b):
    z = x.astype(jnp.float32)
    m = z.mean(-1, keepdims=True)
    v = jnp.square(z - m).mean(-1, keepdims=True)
    return ((z - m) * lax.rsqrt(v + 1e-5) * g + b).astype(x.dtype)


def dropout(key, x, rate):
    """rate in 1/256 steps, so one random byte per element is enough"""
    cut = jnp.round(jnp.asarray(rate, jnp.float32) * 256)
    keep = jax.random.bits(key, x.shape, jnp.uint8) >= cut.astype(jnp.uint8)
    return jnp.where(keep, x * (256 / (256 - cut)).astype(x.dtype), jnp.zeros((), x.dtype))


def dense(x, w, b):
    return x @ w.astype(x.dtype) + b.astype(x.dtype)


def transformer(p, h, heads, key=None, rate=0.1, approx=True, drop_embed=True):
    """Pre-norm causal transformer, the layout of GPT-2. p: dict(h=[layers], lnf_g, lnf_b)"""
    B, L, D = h.shape
    causal = jnp.tril(jnp.ones((L, L), bool))
    keys = None if key is None else jax.random.split(key, 3 * len(p["h"]) + 1)
    if key is not None and drop_embed:
        h = dropout(keys[-1], h, rate)
    for i, q in enumerate(p["h"]):
        x = dense(layer_norm(h, q["ln1_g"], q["ln1_b"]), q["att_w"], q["att_b"])
        Q, K, V = (a.reshape(B, L, heads, D // heads) for a in jnp.split(x, 3, -1))
        a = jnp.einsum("bqhd,bkhd->bhqk", Q, K).astype(jnp.float32) / math.sqrt(D // heads)
        a = jax.nn.softmax(jnp.where(causal, a, -1e9), -1).astype(h.dtype)
        if key is not None:
            a = dropout(keys[3 * i], a, rate)
        x = dense(jnp.einsum("bhqk,bkhd->bqhd", a, V).reshape(B, L, D), q["out_w"], q["out_b"])
        h = h + (x if key is None else dropout(keys[3 * i + 1], x, rate))
        x = dense(layer_norm(h, q["ln2_g"], q["ln2_b"]), q["fc_w"], q["fc_b"])
        x = dense(jax.nn.gelu(x, approximate=approx), q["pr_w"], q["pr_b"])
        h = h + (x if key is None else dropout(keys[3 * i + 2], x, rate))
    return layer_norm(h, p["lnf_g"], p["lnf_b"])


def adamw(p, m, v, g, t, lr, b1=0.9, b2=0.999, eps=1e-8, wd=0.0, clip=1.0):
    """One step. t counts from 1. A step with a gradient that is not finite is skipped (float16 only)."""
    g = jax.tree.map(lambda a: a.astype(jnp.float32) / SCALE, g)
    norm = jnp.sqrt(sum(jnp.sum(jnp.square(a)) for a in jax.tree.leaves(g)))
    ok = jnp.isfinite(norm)
    f = jnp.where(ok, jnp.minimum(1.0, clip / (norm + 1e-6)), 0.0)
    g = jax.tree.map(lambda a: jnp.where(ok, a * f, 0.0), g)
    m = jax.tree.map(lambda a, b: jnp.where(ok, b1 * a + (1 - b1) * b, a), m, g)
    v = jax.tree.map(lambda a, b: jnp.where(ok, b2 * a + (1 - b2) * b * b, a), v, g)
    c1, c2 = 1 - b1 ** t, 1 - b2 ** t
    p = jax.tree.map(lambda a, b, c: jnp.where(ok, a - lr * (b / c1 / (jnp.sqrt(c / c2) + eps) + wd * a), a), p, m, v)
    return p, m, v


# ---------- GPT-2 text of a row, without any tokenizer library ----------
def load_safetensors(path):
    raw = np.memmap(path, np.uint8, "r")
    size = int.from_bytes(raw[:8].tobytes(), "little")
    head = json.loads(raw[8:8 + size].tobytes())
    kind = {"F32": np.float32, "F16": np.float16}
    return {k: np.frombuffer(raw[8 + size + v["data_offsets"][0]:8 + size + v["data_offsets"][1]].tobytes(), kind[v["dtype"]]).reshape(v["shape"])
            for k, v in head.items() if k != "__metadata__" and v["dtype"] in kind}


class BPE:
    """GPT-2 byte pairs, enough for plain ASCII text"""
    def __init__(self, folder):
        self.ids = json.load(open(os.path.join(folder, "vocab.json"), encoding="utf8"))
        rows = open(os.path.join(folder, "merges.txt"), encoding="utf8").read().split("\n")[1:]
        self.rank = {tuple(r.split()): i for i, r in enumerate(rows) if r}

    def word(self, w):
        s = list(w.replace(" ", "\u0120"))
        while len(s) > 1:
            best = min(zip(s, s[1:]), key=lambda q: self.rank.get(q, 1e12))
            if best not in self.rank:
                break
            out, i = [], 0
            while i < len(s):
                if i + 1 < len(s) and (s[i], s[i + 1]) == best:
                    out.append(s[i] + s[i + 1]); i += 2
                else:
                    out.append(s[i]); i += 1
            s = out
        return [self.ids[x] for x in s]

    def __call__(self, text):
        return [t for w in re.findall(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+", text) for t in self.word(w)]


def gpt2_params(folder, vocab, name_text, bpe):
    """GPT-2 small with a small vocabulary. A column name is one token: the mean of the tokens of ', name is'."""
    w = load_safetensors(os.path.join(folder, "model.safetensors"))
    w = {k.replace("transformer.", ""): v.astype(np.float32) for k, v in w.items()}
    E = w["wte.weight"]
    emb = np.stack([E[t] if t < 100_000 else E[bpe(name_text[t - 100_000])].mean(0) for t in vocab])
    lay = lambda i: {a: w[f"h.{i}.{b}"] for a, b in dict(
        ln1_g="ln_1.weight", ln1_b="ln_1.bias", att_w="attn.c_attn.weight", att_b="attn.c_attn.bias", out_w="attn.c_proj.weight", out_b="attn.c_proj.bias",
        ln2_g="ln_2.weight", ln2_b="ln_2.bias", fc_w="mlp.c_fc.weight", fc_b="mlp.c_fc.bias", pr_w="mlp.c_proj.weight", pr_b="mlp.c_proj.bias").items()}
    return dict(wte=emb, wpe=w["wpe.weight"][:96].copy(), h=[lay(i) for i in range(12)], lnf_g=w["ln_f.weight"], lnf_b=w["ln_f.bias"])
