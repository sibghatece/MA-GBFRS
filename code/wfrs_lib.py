"""
wfrs_lib.py  -  noise-aware weighted fuzzy rough set feature selection (WFRS)

Wang, Deng, An, Huang, "A Noise-Aware Weighted Fuzzy Rough Set Model for Feature Selection", IEEE Trans. Fuzzy
Syst. 33(10) (2025) 3504-3514, doi:10.1109/TFUZZ.2025.3596266. No code has been released; this follows the paper
(Definitions 3.1-3.8, Algorithm 1), on numerical features scaled to [0, 1]:

  directed distance   d_B(x -> u) = sum_{a in B} (x_a - u_a)^2 / var(a, class of u)                        (Eq. 9)
                      sample variance (n - 1); a zero variance is replaced by 1 (lambda = 1, Section IV-A)
  relation            R_B(x -> u) = exp(-d_B(x -> u))                                                     (Eq. 10)
  sample weight       w(u) = share of u's own class among its k nearest other samples, distance d_A   (Eqs. 13-14)
  weighted relation   Rw_B(x -> u) = w(u) R_B(x -> u)                                                     (Eq. 15)
  fuzzy decision      D_j(u) = sum_{v in class j} Rw_B(u -> v) / sum_v Rw_B(u -> v)                       (Eq. 21)
  lower approx.       low_j(x) = min_u max(1 - Rw_B(x -> u), D_j(u))                                      (Eq. 17)
  dependency          gamma_B = mean_x max_j low_j(x), gamma of the empty set = 0                     (Eqs. 23-24)
  search              add the feature with the highest dependency while the gain is above delta      (Algorithm 1)

The denominator of Eq. 21 is zero only for a sample u with w(u) = 0; its term in Eq. 17 is then 1 and never the
minimum, so samples of zero weight are left out of the minimum. Ties go to the feature with the lowest index.
Parameters: k = 5, fixed as in Section IV-A of the paper; delta in 0.001, ..., 0.010, the range of its Section IV-C.
A larger delta stops the same path earlier, so the path is computed once, for the smallest delta, and cached.
`KMAX` caps the number of features on wide data.
"""
import hashlib
import numpy as np

KMAX = None
GRID = [dict(delta=round(0.001 * i, 3)) for i in range(1, 11)]
_CACHE = {}


def _prepare(X, y, k):
    """Per-feature relations exp(-d_{a}) between all samples and the samples of non-zero weight, weights, labels."""
    labs, yi = np.unique(y, return_inverse=True)
    var = np.ones((len(labs), X.shape[1]))
    for c in range(len(labs)):
        if (yi == c).sum() > 1:
            var[c] = X[yi == c].var(axis=0, ddof=1)
    var[var == 0] = 1.0
    D = np.zeros((len(yi), len(yi)))
    for a in range(X.shape[1]):
        D += (X[:, a][:, None] - X[:, a][None, :]) ** 2 / var[yi, a][None, :]
    np.fill_diagonal(D, np.inf)
    near = np.argsort(D, axis=1, kind="stable")[:, :min(k, len(yi) - 1)]
    w = (yi[near] == yi[:, None]).mean(axis=1)
    keep = np.flatnonzero(w > 0)
    R = [np.exp(-(X[:, a][:, None] - X[keep, a][None, :]) ** 2 / var[yi[keep], a][None, :]) for a in range(X.shape[1])]
    return R, w[keep], keep, np.eye(len(labs))[yi[keep]]


def _gamma(R, w, keep, H):
    """Dependency of Eq. 24. R: relation (all samples x samples of non-zero weight), H: one-hot labels."""
    Rw = R * w[None, :]
    Dt = Rw[keep] @ H
    Dt /= Dt.sum(axis=1, keepdims=True)
    Q = 1.0 - Rw
    pos = np.zeros(len(R))
    for j in range(H.shape[1]):
        np.maximum(pos, np.maximum(Q, Dt[:, j][None, :]).min(axis=1), out=pos)
    return float(pos.mean())


def wfrs_path(X, y, delta, k=5, kmax=None):
    """Greedy path until the gain is not above delta. Returns the features and their gains."""
    X = np.asarray(X, float)
    d = X.shape[1]
    kmax = d if kmax is None else min(int(kmax), d)
    h = hashlib.sha1(np.ascontiguousarray(X).tobytes()); h.update(np.ascontiguousarray(y).tobytes())
    key = (h.hexdigest(), delta, k, kmax)
    if key in _CACHE:
        return _CACHE[key]
    R, w, keep, H = _prepare(X, np.asarray(y), k)
    sel, gains, g = [], [], 0.0
    if len(keep):
        Rsel = np.ones_like(R[0])
        rest = list(range(d))
        while rest and len(sel) < kmax:
            v = [_gamma(Rsel * R[a], w, keep, H) for a in rest]
            j = int(np.argmax(v))
            if not v[j] - g > delta:
                break
            gains.append(v[j] - g); g = v[j]
            a = rest.pop(j); sel.append(a); Rsel = Rsel * R[a]
    if len(_CACHE) > 400:
        _CACHE.clear()
    _CACHE[key] = (tuple(sel), tuple(gains))
    return _CACHE[key]


def wfrs_reduce(X, y, delta=0.005, k=5):
    sel, gains = wfrs_path(X, y, min(GRID[0]["delta"], delta), k, KMAX)
    n = next((i for i, v in enumerate(gains) if not v > delta), len(sel))
    return list(sel[:n])
