"""Pure-Python statistics used by the analysis: capture-recapture estimators (Chapman, three-source
log-linear with AIC, Chao lower bound), bootstrap, Wilson intervals, exact McNemar, Holm, Wilcoxon
signed-rank, Cochran-Armitage trend test."""
from __future__ import annotations

import itertools
import math
import random


# ------------------------------------------------------------------ capture-recapture
def chapman(n_a: int, n_b: int, m: int):
    N = (n_a + 1) * (n_b + 1) / (m + 1) - 1
    var = (n_a + 1) * (n_b + 1) * (n_a - m) * (n_b - m) / ((m + 1) ** 2 * (m + 2))
    return N, var


HIST = [h for h in itertools.product((0, 1), repeat=3) if any(h)]     # 7 observable capture histories


def _solve(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-12:
            raise ValueError("singular")
        M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                if f:
                    M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [M[i][n] / M[i][i] for i in range(n)]


def _design(h, inter):
    row = [1.0, float(h[0]), float(h[1]), float(h[2])]
    for (i, j) in inter:
        row.append(float(h[i] * h[j]))
    return row


def _poisson_fit(counts, inter, iters=60):
    X = [_design(h, inter) for h in HIST]
    y = [float(counts.get(h, 0)) for h in HIST]
    k = len(X[0])
    beta = [math.log(max(sum(y) / len(y), 0.5))] + [0.0] * (k - 1)
    for _ in range(iters):
        eta = [sum(a * b for a, b in zip(x, beta)) for x in X]
        mu = [math.exp(min(e, 50)) for e in eta]
        W = mu
        z = [e + (yy - m) / m for e, yy, m in zip(eta, y, mu)]
        A = [[sum(W[i] * X[i][a] * X[i][b] for i in range(len(X))) for b in range(k)] for a in range(k)]
        bb = [sum(W[i] * X[i][a] * z[i] for i in range(len(X))) for a in range(k)]
        new = _solve(A, bb)
        if max(abs(a - b) for a, b in zip(new, beta)) < 1e-9:
            beta = new
            break
        beta = new
    mu = [math.exp(min(sum(a * b for a, b in zip(x, beta)), 50)) for x in X]
    ll = sum(yy * math.log(m) - m - math.lgamma(yy + 1) for yy, m in zip(y, mu))
    return beta, ll, k


def loglinear3(counts: dict):
    """Eight hierarchical models (independence + every subset of the three pairwise interactions); AIC picks
    one; the unobserved cell (0,0,0) is exp(intercept). Returns (N_hat, model) or (None, reason)."""
    n = sum(counts.get(h, 0) for h in HIST)
    if n == 0:
        return None, "empty"
    pairs = [(0, 1), (0, 2), (1, 2)]
    best = None
    for r in range(4):
        for inter in itertools.combinations(pairs, r):
            try:
                beta, ll, k = _poisson_fit(counts, inter)
            except (ValueError, OverflowError, ZeroDivisionError):
                continue
            aic = 2 * k - 2 * ll
            n0 = math.exp(min(beta[0], 50))
            if not math.isfinite(n0) or n0 > 1e7:
                continue
            if best is None or aic < best[0] - 1e-9:
                best = (aic, n + n0, "+".join(f"{a}{b}" for a, b in inter) or "indep")
    if best is None:
        return None, "no model converged"
    return best[1], best[2]


def chao_lb(freqs: dict):
    """freqs: k -> number of items captured exactly k times (k = 1..3)."""
    n = sum(freqs.values())
    f1, f2 = freqs.get(1, 0), freqs.get(2, 0)
    if f2 > 0:
        return n + f1 * f1 / (2 * f2)
    return n + f1 * (f1 - 1) / 2


# ------------------------------------------------------------------ intervals and tests
def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))


def percentile(xs, q):
    xs = sorted(x for x in xs if x is not None and math.isfinite(x))
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def mcnemar_exact(b: int, c: int):
    """Two-sided exact McNemar p from discordant counts b (first only) and c (second only)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def holm(ps: dict):
    items = sorted(ps.items(), key=lambda x: x[1])
    m = len(items)
    out, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        run = max(run, adj)
        out[k] = run
    return out


def wilcoxon_one_sided(diffs):
    """H1: median(diffs) > 0. Normal approximation with continuity and tie correction."""
    d = [x for x in diffs if x != 0]
    n = len(d)
    if n == 0:
        return {"n": 0, "W": 0, "p": 1.0}
    ranks = sorted(range(n), key=lambda i: abs(d[i]))
    r = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(d[ranks[j + 1]]) == abs(d[ranks[i]]):
            j += 1
        for k in range(i, j + 1):
            r[ranks[k]] = (i + j) / 2 + 1
        i = j + 1
    W = sum(rr for rr, x in zip(r, d) if x > 0)
    mu = n * (n + 1) / 4
    sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    zz = (W - mu - 0.5) / sd if sd else 0.0
    p = 0.5 * math.erfc(zz / math.sqrt(2))
    return {"n": n, "W": W, "z": round(zz, 3), "p": p}


def cochran_armitage(ks, ns, scores=None):
    """Trend in proportions k_i/n_i over ordered groups; two-sided p."""
    scores = scores or list(range(len(ks)))
    N, K = sum(ns), sum(ks)
    if N == 0 or K in (0, N):
        return {"z": 0.0, "p": 1.0}
    p = K / N
    T = sum(s * (k - n * p) for s, k, n in zip(scores, ks, ns))
    V = p * (1 - p) * (sum(n * s * s for s, n in zip(scores, ns)) - sum(n * s for s, n in zip(scores, ns)) ** 2 / N)
    if V <= 0:
        return {"z": 0.0, "p": 1.0}
    z = T / math.sqrt(V)
    return {"z": round(z, 3), "p": math.erfc(abs(z) / math.sqrt(2))}


def paired_bootstrap_diff(a, b, reps=2000, seed=7, level=0.90):
    """CI for mean(a) - mean(b) over paired 0/1 (or real) outcomes."""
    n = len(a)
    if n == 0:
        return None
    rng = random.Random(seed)
    ds = []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        ds.append(sum(a[i] - b[i] for i in idx) / n)
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return {"diff": sum(x - y for x, y in zip(a, b)) / n, "lo": percentile(ds, lo), "hi": percentile(ds, hi)}
