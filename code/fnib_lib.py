"""
fnib_lib.py  -  noise-aware fuzzy rough set feature selection (NFRS model, FNIB algorithm)

Yang, Chen, Li, Luo, "A noise-aware fuzzy rough set approach for feature selection", Knowledge-Based
Systems 250 (2022) 109092, doi:10.1016/j.knosys.2022.109092. No code has been released; this follows the
paper (Definitions 1-15, Algorithm 1), on numerical features scaled to [0, 1]:

  distance        HE_B(x, y) = sqrt(sum_{a in B} (x_a - y_a)^2)                               (Eq. 3)
  neighbourhood   K_B(x): x and its k - 1 nearest other samples; S_B(x): members of K_B(x) in x's class
  local density   LD_B(x) = 1 / (1 + sum_{y in S_B(x)} HE_B(x, y))
  density factor  LDF(x) = mean_{y in K_B(x)} LD_B(y) / LD_B(x)                                (Eq. 5)
  sample weight   W_B(x) = 0 if |S| = 1 or LDF > lambda; 1 if |S| = k and LDF <= lambda;
                  min(LDF |S| / k, 1) otherwise                                               (Def. 4)
  relation        R^W_B(x, y) = W_B(y) exp(-HE_B(x, y)^2 / (2 delta^2))                     (Eqs. 6-7)
  approximations  low_X(x) = min_{y not in X} (1 - R^W_B(x, y)),  up_X(x) = max_{y in X} R^W_B(x, y)
  dependencies    gamma_POS = sum_{W(x) != 0} max_X low_X(x) / |U|,  gamma_UP = same with up   (Eqs. 13, 15)
  separability    SDR_B = gamma_POS + gamma_UP, SDR_empty = 0                                   (Eq. 16)
  significance    Sig(c, B) = Sep(c, B) + Ind(c, B), Sep = SDR_{B+c} - SDR_B                (Eqs. 17, 20)
  search          forward greedy ranking by Sig (Eq. 21); the subset is the prefix of the ranking that
                  classifies best (Algorithm 1), here a grid of prefix fractions.

Neighbourhood and local density are written as the paper's worked Example 1 computes them: with the raw
Table 1 data, k = 3, delta = 1 and lambda = 1.5, this code reproduces W_C, W_c1..W_c4, gamma = 0.476 / 0.956
and SDR_c1..c4 = 1.268 / 1.228 / 0.443 / 0.981 exactly (test_fnib_example in this file). Eq. (4) as printed
(neighbours excluding x, density sum divided by 1 + k) does not reproduce them.

Ind, two readings. Eq. (19) gives Ind(c, B) = SDR_{C-B} - SDR_{C-B-c} (IND_SIGN = -1 below: the argmax picks
the feature whose removal lowers the rest the most). The worked Example 3 adds +0.093 for c1, which is
SDR_{C-B-c} - SDR_{C-B} (IND_SIGN = +1). `IND_SIGN` selects the reading; the default is the worked
example's, the authors' own computation (Sonar, 10-fold, 3-NN, best of GRID: 88.5 percent against 86.5 for
Eq. (19); the paper reports 90.87 with a finer subset-size search).

Parameters: k = 10 (the paper's setting); delta and lambda from the paper's recommended region
(delta in [0.1, 0.4], lambda in [1, 1.8], Section 5.4); prefix fraction. `KMAX` caps the ranking on wide data,
as for the other ranking methods.
"""
import hashlib
import numpy as np

KMAX = None
IND_SIGN = +1
_CACHE = {}


def _weights(D2, yi, k, lam):
    n = len(yi)
    D = np.sqrt(np.maximum(D2, 0.0))
    kk = min(k, n)
    Ds = D.copy()
    np.fill_diagonal(Ds, -1.0)                                        # x itself is always in K(x)
    nn = np.argpartition(Ds, kk - 1, axis=1)[:, :kk] if kk < n else np.tile(np.arange(n), (n, 1))
    same = yi[nn] == yi[:, None]
    dist = np.take_along_axis(D, nn, axis=1)
    ns = same.sum(1)
    LD = 1.0 / (1.0 + (dist * same).sum(1))
    LDF = LD[nn].mean(1) / LD
    return np.where((ns <= 1) | (LDF > lam), 0.0,
                    np.where(ns == kk, 1.0, np.minimum(LDF * ns / kk, 1.0)))


def _sdr(D2, yi, onehot, k, lam, delta):
    """POS(x) = max_q min_{y not in q} (1 - R^W(x, y)) = 1 - (second largest over classes of max_{y in q} R^W(x, y));
    UP(x) = max_q max_{y in q} R^W(x, y). Columns are grouped by class once, so one pass gives all class maxima."""
    W = _weights(D2, yi, k, lam)
    n = len(yi)
    order, starts = _class_blocks(yi)
    RW = np.exp(-D2[:, order] / (2.0 * delta ** 2)) * W[order][None, :]
    M = np.maximum.reduceat(RW, starts, axis=1)                         # n x Q class maxima
    if M.shape[1] > 1:
        top2 = np.partition(M, M.shape[1] - 2, axis=1)[:, -2:]
        pos, up = 1.0 - top2[:, 0], top2[:, 1]
    else:
        pos, up = np.ones(n), M[:, 0]
    keep = W != 0
    return float(pos[keep].sum() / n + up[keep].sum() / n)


def _class_blocks(yi):
    order = np.argsort(yi, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(yi[order]) != 0])
    return order, starts


def fnib_rank(X, y, delta=0.2, lam=1.4, k=10, kmax=None):
    X = np.asarray(X, float)
    n, d = X.shape
    kmax = d if kmax is None else min(int(kmax), d)
    h = hashlib.sha1(np.ascontiguousarray(X).tobytes()); h.update(np.ascontiguousarray(y).tobytes())
    key = (h.hexdigest(), delta, lam, k, kmax, IND_SIGN)
    if key in _CACHE:
        return list(_CACHE[key])
    labs, yi = np.unique(y, return_inverse=True)
    onehot = np.eye(len(labs), dtype=bool)[yi]
    col = lambda a: (X[:, a][:, None] - X[:, a][None, :]) ** 2
    D2sel = np.zeros((n, n))
    D2rest = np.zeros((n, n))
    for a in range(d):
        D2rest += col(a)                                               # C - B
    sel, rest = [], list(range(d))
    while rest and len(sel) < kmax:
        best = None
        for c in rest:
            dc = col(c)
            s_add = _sdr(D2sel + dc, yi, onehot, k, lam, delta)
            s_rem = _sdr(D2rest - dc, yi, onehot, k, lam, delta) if len(rest) > 1 else 0.0
            score = s_add + IND_SIGN * s_rem                          # argmax of Sig, Eq. (21)
            if best is None or score > best[0]:
                best = (score, c)
        c = best[1]
        dc = col(c)
        D2sel = D2sel + dc; D2rest = D2rest - dc
        sel.append(c); rest.remove(c)
    if len(_CACHE) > 400:
        _CACHE.clear()
    _CACHE[key] = tuple(sel)
    return sel


def fnib_reduce(X, y, delta=0.2, lam=1.4, frac=0.5):
    b = X.shape[1] if KMAX is None else min(X.shape[1], KMAX)
    r = fnib_rank(X, y, delta, lam, 10, int(np.ceil(0.9 * b)))
    kk = max(1, min(len(r), int(round(frac * b))))
    return r[:kk]


GRID = [dict(delta=dl, lam=lm, frac=f) for dl in (0.2, 0.4) for lm in (1.2, 1.6)
        for f in (0.1, 0.3, 0.5, 0.7, 0.9)]


def test_fnib_example():
    """Paper's Example 1-3 (Table 1, k = 3, delta = 1, lambda = 1.5)."""
    R = np.array([[0.2, 0.4, 0.8, 0.6], [0.3, 0.3, 0.4, 0.6], [0.1, 0.2, 0.6, 0.5],
                  [0.1, 0.2, 0.3, 0.3], [0.3, 0.3, 0.1, 0.9], [0.15, 0.1, 0.9, 0.1]])
    X = (R - R.min(0)) / (R.max(0) - R.min(0))
    yi = np.array([1, 1, 0, 0, 1, 0]); oh = np.eye(2, dtype=bool)[yi]
    D2 = lambda cols: sum((X[:, a][:, None] - X[:, a][None, :]) ** 2 for a in cols)
    W = lambda cols: np.round(_weights(D2(cols), yi, 3, 1.5), 3)
    assert (W(range(4)) == [0.573, 1, 1, 1, 1, 1]).all()
    assert (W([0]) == [0.667, 1, 1, 1, 1, 1]).all() and (W([1]) == [1, .667, .667, .667, .667, 1]).all()
    assert (W([2]) == [0, 0, 0, 0, .833, .833]).all() and (W([3]) == [.667, .667, 0, 1, 1, 1]).all()
    sd = [round(_sdr(D2(c), yi, oh, 3, 1.5, 1.0), 3) for c in ([0, 1, 2, 3], [0], [1], [2], [3])]
    assert sd == [1.432, 1.268, 1.228, 0.443, 0.981], sd
    return True
