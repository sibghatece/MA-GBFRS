"""
sfw_lib.py  -  weighted fuzzy rough set feature selection (WFRS model, SFW algorithm)

Yang, Chen, Li, et al., "Adaptive feature selection with weighted fuzzy rough sets for noisy data", Fuzzy Sets
and Systems 518 (2025) 109499. No code has been released; this follows the paper (Eqs. 3-20, Algorithm 1),
on numerical features scaled to [0, 1]:

  step 1  high-density region H. kNN(x): the k nearest other samples of x's own class (Section 3.1);
          rho(x) = (1 + |kNN(x)|) / (1 + sum_{y in kNN(x)} HE_C(x, y))                       (Eq. 3)
          LDF(x) = mean_{y in kNN(x)} rho(y) / rho(x)                                          (Eq. 15)
          H = union of kNN(x) over all x with LDF(x) <= 1                                   (Alg. 1, 4-7)
  model   R_B(x, y) = exp(-M_B(x, y)^2 / (2 alpha^2)), M_B the feature-weighted distance        (Eqs. 4-5)
          lower and upper approximations take y in H, y != x only                               (Eqs. 6-7)
          POS(x): 1 - similarity of x to its nearest sample of another class in H; NOG(x): similarity
          of x to its nearest sample of its own class in H (the two neighbours of Section 2.2.4)
          AM(x) = POS(x) + NOG(x); Rel(B) = mean AM = gamma_P + gamma_N = Sep_B                 (Eqs. 10-18)
  step 2  feature weights, distances unweighted (W = I): Red(a, b) = Rel(a) + Rel(b) - Rel(ab);
          w(a) = NRel(a) - mean_{b != a} NRed(a, b), NRel and NRed min-max normalised          (Eqs. 12-13)
          scale s(a) = 1 / (1 + exp(-w(a))), W(a, a) = s(a)^2                                   (Eq. 14)
  step 3  forward greedy ranking by sig(a, B) = Sep_{B+a} - Sep_B in the weighted space        (Eqs. 19-20)
  step 4  top-N of the ranking; here a grid of prefix fractions, as for the other ranking methods.

All methods in this study are compared on the feature subsets they select; SFW's feature weights are used
inside its own search but are not passed on to the classifiers (the paper's FS-FW variant).
Parameters: alpha and k (the paper reports its best results for alpha in [0.1, 0.5] and k in [5, 20],
Section 4.3); prefix fraction. `KMAX` caps the ranking on wide data.
"""
import hashlib
import numpy as np

KMAX = None
_CACHE = {}


def _high_density(X, yi, k):
    n = len(yi)
    D = np.sqrt(np.maximum(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1), 0.0)) if n * n * X.shape[1] <= 3e7 \
        else np.sqrt(np.maximum(sum((X[:, a][:, None] - X[:, a][None, :]) ** 2 for a in range(X.shape[1])), 0.0))
    nbrs = []
    rho = np.zeros(n)
    for i in range(n):
        same = np.flatnonzero((yi == yi[i]) & (np.arange(n) != i))
        if len(same) == 0:
            nbrs.append(same); rho[i] = 1.0; continue
        kk = min(k, len(same))
        nb = same[np.argpartition(D[i, same], kk - 1)[:kk]] if kk < len(same) else same
        nbrs.append(nb)
        rho[i] = (1.0 + len(nb)) / (1.0 + D[i, nb].sum())
    H = np.zeros(n, bool)
    for i in range(n):
        if len(nbrs[i]) and rho[nbrs[i]].mean() / rho[i] <= 1.0:
            H[nbrs[i]] = True
    if not H.any() or len(np.unique(yi[H])) < len(np.unique(yi)):
        H[:] = True                                                    # fallback: every class must be present
    return np.flatnonzero(H)


def _rel(D2, same, diff, alpha):
    """D2: n x h squared distances (x in U, y in H); same / diff: masks of y in H in x's class (y != x) / not."""
    R = np.exp(-D2 / (2.0 * alpha ** 2))
    pos = 1.0 - np.where(diff, R, 0.0).max(1)
    nog = np.where(same, R, 0.0).max(1)
    return float((pos + nog).mean())


def sfw_rank(X, y, alpha=0.3, k=10, kmax=None):
    X = np.asarray(X, float)
    n, d = X.shape
    kmax = d if kmax is None else min(int(kmax), d)
    h = hashlib.sha1(np.ascontiguousarray(X).tobytes()); h.update(np.ascontiguousarray(y).tobytes())
    key = (h.hexdigest(), alpha, k, kmax)
    if key in _CACHE:
        return list(_CACHE[key])
    labs, yi = np.unique(y, return_inverse=True)
    H = _high_density(X, yi, k)
    same = (yi[:, None] == yi[H][None, :]) & (np.arange(n)[:, None] != H[None, :])
    diff = yi[:, None] != yi[H][None, :]
    sq = [(X[:, a][:, None] - X[H, a][None, :]) ** 2 for a in range(d)]      # n x h per feature
    # step 2: feature weights from single features and pairs, unweighted distances
    rel1 = np.array([_rel(sq[a], same, diff, alpha) for a in range(d)])
    red = np.zeros((d, d))
    for a in range(d):
        for b in range(a + 1, d):
            red[a, b] = red[b, a] = rel1[a] + rel1[b] - _rel(sq[a] + sq[b], same, diff, alpha)
    nrel = (rel1 - rel1.min()) / (rel1.max() - rel1.min()) if rel1.max() > rel1.min() else np.zeros(d)
    if d > 1:
        off = red[~np.eye(d, dtype=bool)]
        lo, hi = off.min(), off.max()
        nred = (red - lo) / (hi - lo) if hi > lo else np.zeros((d, d))
        np.fill_diagonal(nred, 0.0)
        w = nrel - nred.sum(1) / (d - 1)
    else:
        w = nrel
    s2 = (1.0 / (1.0 + np.exp(-w))) ** 2
    # step 3: greedy ranking in the weighted space
    D2sel = np.zeros((n, len(H)))
    sep_sel = 0.0
    sel, rest = [], list(range(d))
    while rest and len(sel) < kmax:
        best = None
        for a in rest:
            v = _rel(D2sel + s2[a] * sq[a], same, diff, alpha)
            if best is None or v - sep_sel > best[0]:
                best = (v - sep_sel, a, v)
        _, a, v = best
        D2sel = D2sel + s2[a] * sq[a]; sep_sel = v
        sel.append(a); rest.remove(a)
    if len(_CACHE) > 400:
        _CACHE.clear()
    _CACHE[key] = tuple(sel)
    return sel


def sfw_reduce(X, y, alpha=0.3, k=10, frac=0.5):
    b = X.shape[1] if KMAX is None else min(X.shape[1], KMAX)
    r = sfw_rank(X, y, alpha, k, int(np.ceil(0.9 * b)))
    kk = max(1, min(len(r), int(round(frac * b))))
    return r[:kk]


GRID = [dict(alpha=al, k=kk, frac=f) for al in (0.2, 0.4) for kk in (5, 10)
        for f in (0.1, 0.3, 0.5, 0.7, 0.9)]
