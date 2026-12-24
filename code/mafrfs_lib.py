"""
mafrfs_lib.py  -  Margin-aware fuzzy rough feature selection (MAFRFS), FD+ variant

Xu, Shang, Liu, Ju, Yang, Pedrycz, "Margin-Aware Fuzzy Rough Feature Selection: Bridging Uncertainty
Characterization and Pattern Classification", IEEE Trans. Fuzzy Syst. 34(1) (2026) 138-151,
doi:10.1109/TFUZZ.2025.3625901 (arXiv:2505.15250). No code has been released; this follows the paper:

  fuzzy similarity   R_B(xi, xj) = min_{a in B} (1 - |xi_a - xj_a|) on features scaled to [0, 1]
                     (the paper fixes the T-norm to min but does not print the per-feature relation;
                     1 - |difference| is the usual choice on [0, 1] data)
  fuzzy label        L_q(xi) = sum_j R_A(xi, xj) [xj in class q] / sum_j R_A(xi, xj)       (Eq. 4, all features A)
  lower approx.      low_q(xi) = min_j max(1 - R_B(xi, xj), L_q(xj))      (Eq. 5, S = max, N(r) = 1 - r)
  fuzzy dependency   FD(B) = mean_i max_q low_q(xi)                                         (Eq. 7)
  within margin      Theta = sum_q mean_{i in q} ||x_i - mu_q||                            (Eqs. 14-15)
  between margin     global: Lambda = sum_q ||mu_q - mu||;  local: Delta = sum_{q<q'} ||mu_q - mu_q'||  (Eqs. 18, 20)
  WBMR               Theta / Lambda (global) or Theta / Delta (local)                        (Eqs. 21-22)
  search             Algorithm 2: per step, a pool of `sop` features is filled one by one, each the
                     feature with the largest FD gain over (selected + pool); the pool member that gives
                     the lowest WBMR is added. The output is a ranking.

The paper evaluates the top 30, 50, 70 and 90 percent of the ranking and picks sop from {2, 3, 4} and
the global or local margin per task. Here these three choices form the parameter grid, tuned like
every other method's parameter. `kmax` caps the ranking length on wide datasets.
"""
import hashlib
import numpy as np

_CACHE = {}
KMAX = None   # cap on the ranking (None = all features); set by the runner for wide data


def _key(X, y, sop, wbmr, kmax):
    h = hashlib.sha1(np.ascontiguousarray(X, dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(y).tobytes())
    return (h.hexdigest(), sop, wbmr, kmax)


def mafrfs_rank(X, y, sop=3, wbmr="L", kmax=None):
    """Ranked list of feature indices, length min(kmax, ceil(0.9 * d))."""
    X = np.asarray(X, dtype=np.float32)
    n, d = X.shape
    kmax = int(np.ceil(0.9 * d)) if kmax is None else min(int(kmax), d)
    key = _key(X, y, sop, wbmr, kmax)
    if key in _CACHE:
        return list(_CACHE[key])
    labs, yi = np.unique(y, return_inverse=True)
    p = len(labs)
    onehot = np.eye(p, dtype=np.float32)[yi]                       # n x p

    def sim1(a):
        return 1.0 - np.abs(X[:, a][:, None] - X[:, a][None, :])

    # fuzzy labels on all features (Eq. 4)
    RA = np.ones((n, n), np.float32)
    for a in range(d):
        np.minimum(RA, sim1(a), out=RA)
    L = (RA @ onehot) / RA.sum(1, keepdims=True)                     # n x p

    def fd(R):
        A = 1.0 - R
        best = np.zeros(n, np.float32)
        for q in range(p):
            np.maximum(best, np.maximum(A, L[None, :, q]).min(1), out=best)
        return float(best.mean())

    # incremental margin bookkeeping
    cnt = onehot.sum(0)                                              # p
    sq_own = np.zeros(n)                                             # ||x_i - mu_{q(i)}||^2 on selected
    sq_glob = np.zeros(p)                                            # ||mu_q - mu||^2
    sq_pair = np.zeros((p, p))                                       # ||mu_q - mu_q'||^2
    iu = np.triu_indices(p, 1)

    def wbmr_with(a):
        mu_q = (onehot.T @ X[:, a]) / cnt                            # p
        mu = X[:, a].mean()
        own = sq_own + (X[:, a] - mu_q[yi]) ** 2
        theta = sum(np.sqrt(own[yi == q]).mean() for q in range(p))
        if wbmr == "G":
            btw = np.sqrt(sq_glob + (mu_q - mu) ** 2).sum()
        else:
            btw = np.sqrt((sq_pair + (mu_q[:, None] - mu_q[None, :]) ** 2)[iu]).sum()
        return theta / btw if btw > 0 else np.inf, own, mu_q, mu

    sel, rest = [], list(range(d))
    Rsel = np.ones((n, n), np.float32)
    while len(sel) < kmax and rest:
        pool, Rpool, cand = [], Rsel.copy(), list(rest)
        fd_pool = fd(Rpool)
        while len(pool) < min(sop, len(rest)):
            best = None
            for a in cand:
                g = fd(np.minimum(Rpool, sim1(a))) - fd_pool
                if best is None or g > best[0]:
                    best = (g, a)
            pool.append(best[1]); cand.remove(best[1])
            np.minimum(Rpool, sim1(best[1]), out=Rpool)
            fd_pool = fd(Rpool)
        scores = [(wbmr_with(a)[0], a) for a in pool]
        a = min(scores)[1]
        _, sq_own, mu_q, mu = wbmr_with(a)
        sq_glob = sq_glob + (mu_q - mu) ** 2
        sq_pair = sq_pair + (mu_q[:, None] - mu_q[None, :]) ** 2
        sel.append(a); rest.remove(a)
        np.minimum(Rsel, sim1(a), out=Rsel)
    if len(_CACHE) > 400:
        _CACHE.clear()
    _CACHE[key] = tuple(sel)
    return sel


def mafrfs_reduce(X, y, sop=3, wbmr="L", frac=0.5):
    """Top round(frac * b) features of the MAFRFS ranking, b = d, or KMAX on wide data."""
    b = X.shape[1] if KMAX is None else min(X.shape[1], KMAX)
    r = mafrfs_rank(X, y, sop, wbmr, int(np.ceil(0.9 * b)))
    k = max(1, min(len(r), int(round(frac * b))))
    return r[:k]


GRID = [dict(sop=s, wbmr=w, frac=f) for s in (2, 3, 4) for w in ("G", "L") for f in (0.3, 0.5, 0.7, 0.9)]
