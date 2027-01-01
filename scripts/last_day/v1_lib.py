"""Public score of a ranking without knowing the answers. A test row is a public Yes with weight u, a public No with weight v (the rest is private). AUC of a ranking r = sum u_i v_j [r_i > r_j] / (sum u * sum v).
Known public scores of other files correct u and v (smallest correction that explains them), then any new ranking can be scored in advance."""
import os, numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"; D = R + "last_day/"
def order(r): return np.argsort(r, kind="stable")
def places(o, u, v):
    """for the order o: share of No-weight below every row and share of Yes-weight above it (half of the own weight)"""
    uo, vo = u[o], v[o]; U, V = uo.sum(), vo.sum(); a1 = np.empty(len(o)); a0 = np.empty(len(o)); a1[o] = (np.cumsum(vo) - vo / 2) / V; a0[o] = 1 - (np.cumsum(uo) - uo / 2) / U; return a1, a0
def auc(o, u, v):
    uo, vo = u[o], v[o]; return float((uo * (np.cumsum(vo) - vo / 2)).sum() / (uo.sum() * vo.sum()))
def fit(orders, scores, p, share=.2, noise=None, extra=None, rounds=6, prior=1.0, verbose=False):
    """Weights u, v after seeing the public scores. noise: error of every score in units of 0.00001 (rounding is 0.29). extra: list of (direction on p in log-odds, spread) for doubts about p itself.
    Gauss-Newton: linear in the weights, repeated around the new weights."""
    M, n = len(orders), len(p); noise = np.full(M, .29) if noise is None else np.asarray(noise, float); lam = np.zeros(M); u, v = share * p, share * (1 - p); b = np.asarray(scores) * 1e5
    for it in range(rounds):
        U, V = u.sum(), v.sum(); A1 = np.empty((M, n), np.float32); A0 = np.empty((M, n), np.float32); S = np.empty(M)
        for f, o in enumerate(orders): a1, a0 = places(o, u, v); S[f] = (u * a1).sum() / U; A1[f] = (a1 - S[f]) / U * 1e5; A0[f] = (a0 - S[f]) / V * 1e5
        S = S * 1e5; C = prior * ((A1 * u) @ A1.T + (A0 * v) @ A0.T - (A1 * u + A0 * v) @ (A1 * u + A0 * v).T).astype(float); res = b - S; mu = res.mean() * 0
        # a common shift of all scores is free (the public rows can be a bit easier or harder as a whole); the prior already allows it
        d = np.linalg.solve(C + np.diag(noise ** 2), res - noise ** 2 * lam) if it else np.linalg.solve(C + np.diag(noise ** 2), res); lam = lam + d
        t1 = d @ A1 * prior; t0 = d @ A0 * prior; w1 = u * np.exp(np.clip(t1, -3, 3)); w0 = v * np.exp(np.clip(t0, -3, 3)); wp = 1 - u - v; Z = w1 + w0 + wp; u, v = w1 / Z, w0 / Z
        if verbose: print(f"  round {it}: largest miss {np.abs(res).max():.2f}, size of the change {np.abs(d).max():.3f}", flush=True)
    return u, v, lam
