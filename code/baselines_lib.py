"""
baselines_lib.py
Six fuzzy / neighborhood rough-set feature-selection baselines, written from the original papers.
Every function takes X scaled to [0, 1] (n x d) and integer labels y, and returns the list of
selected feature indices in the order they were added.

  fnrs_reduce    FNRS    Wang, Shao, He, Qian, Qi, Knowledge-Based Systems 111 (2016) 173-179
                         doi:10.1016/j.knosys.2016.08.009
                         r_ij = rho*(1-|xi-xj|) if |xi-xj| <= 1-lam else 0 (rho = 0.5, as in the paper);
                         R_B = min over B; fuzzy decision D~_i(x) = |[x]_A n D_i| / |[x]_A|;
                         granule [x]^lam_B(y) = R_B(x,y) if R_B(x,y) >= lam else 0;
                         variable-precision lower approximation: x in D_i is positive if
                         I([x]^lam_B, D~_i) >= alpha, I(A,B) = |{y : A(y) <= B(y)}| / |U|;
                         dependency = |POS| / |U|; greedy forward search while SIG > 0.
  handi_reduce   HANDI   Wang, Hu, Wang, Chen, Qian, Dong, IEEE TNNLS 29(7) (2018) 2986-2999
                         doi:10.1109/TNNLS.2017.2710422
                         crisp neighborhood relation, Chebyshev distance <= delta;
                         H(D|B) = log(|R_B| / |R_B n R_D|); SIG = H(D|red) - H(D|red+a);
                         add while SIG > eta (eta = 0.001, the paper's value for low-dimensional data).
  fie_reduce     FAR_FIE Hu, Yu, Xie, Pattern Recognition Letters 27(5) (2006) 414-423
                         doi:10.1016/j.patrec.2005.09.004
                         triangle similarity r_ij = max(0, 1 - |xi-xj|/w) per attribute (width w not given
                         in the paper; tuned); R_B = min over B;
                         H(d|B) = -(1/n) sum_i log(|[xi]_B n [xi]_d| / |[xi]_B|); add while SIG > 0
                         (Algorithm 2 with threshold k = 0).
  nder_reduce    FS_NDEM Hu, Pedrycz, Yu, Lang, IEEE TSMC-B 40(1) (2010) 137-150
                         doi:10.1109/TSMCB.2009.2024166
                         neighborhood = intersection of per-feature neighborhoods |xi-xj| <= delta;
                         neighborhood decision = majority class in the neighborhood (a sample is an
                         error only if another class is strictly more frequent, as in the paper's text);
                         NRR = 1 - NDER; add while SIG = NRR(red+a) - NRR(red) > 0.
  frdmar_reduce  FRDMAR  Chen, Zhao, Fuzzy Sets and Systems 161(13) (2010) 1871-1883
                         doi:10.1016/j.fss.2009.12.010
                         global reduction (K = U/D) by the fuzzy discernibility matrix and the Johnson
                         heuristic of Algorithm 4.1 (core, then most frequent attribute, then removal of
                         redundant attributes). R_k(xi,xj) = 1 - |xi-xj| with the Lukasiewicz pair
                         (T_L, residual implicator) of the paper's Example 3.11, so that
                         c_ij = {a : R_a(xi,xj) <= max_{u not in [xi]_D} Sim(R)(xi,u)} for xj in another class.
                         (With the min t-norm of the paper's experiments the lower approximation is 0/1 on
                         raw numeric data and every c_ij holds all attributes; Lukasiewicz avoids that.)
  frfs_reduce    FRFS    Jensen, Shen, IEEE TFS 17(4) (2009) 824-838, doi:10.1109/TFUZZ.2008.924209;
                         implementation: fuzzy-rough-learn 0.2.2 (OWA lower approximation of Cornelis,
                         Verbiest, Jensen, RSKT 2010), default settings.
"""
import numpy as np

EPS = 1e-12
KMAX = None   # cap on the number of selected attributes (None = no cap); set by the runner for wide data


def _absdiff(X):
    """|xi - xj| for every attribute: n x n x d (float32). Kept for reference; the selectors below
    build one attribute at a time with _col, which gives the same values in O(n^2) memory."""
    X = X.astype(np.float32)
    return np.abs(X[:, None, :] - X[None, :, :])


def _col(Xf, a):
    """|xi_a - xj_a| for one attribute a of the float32 matrix Xf: n x n."""
    c = Xf[:, a]
    return np.abs(c[:, None] - c[None, :])


def _greedy(score_fn, d, stop_gain):
    """Forward search: add the attribute with the best score while the gain exceeds stop_gain.
    score_fn(state, a) -> (score, new_state); state None means the empty set."""
    sel, rest, state, cur = [], list(range(d)), None, score_fn(None, None)[0]
    while rest and (KMAX is None or len(sel) < KMAX):
        best = None
        for a in rest:
            s, st = score_fn(state, a)
            if best is None or s > best[0]:
                best = (s, a, st)
        if best[0] - cur > stop_gain:
            cur, state = best[0], best[2]
            sel.append(best[1]); rest.remove(best[1])
        else:
            break
    return sel


# ---------------------------------------------------------------------------- FNRS
def fnrs_reduce(X, y, lam=0.3, alpha=0.75, rho=0.5):
    n, d = X.shape
    Xf = X.astype(np.float32)

    def Ra(a):                                                              # n x n, attribute a
        D = _col(Xf, a)
        return np.where(D <= 1.0 - lam, rho * (1.0 - D), 0.0).astype(np.float32)
    RA = Ra(0)
    for a in range(1, d):
        np.minimum(RA, Ra(a), out=RA)
    cls = np.unique(y)
    onehot = (y[:, None] == cls[None, :]).astype(np.float32)               # n x r
    Dt = (RA @ onehot) / np.maximum(RA.sum(1, keepdims=True), EPS)          # fuzzy decision, n x r
    own = np.searchsorted(cls, y)
    Dt_own_rows = Dt[:, own].T            # row x: D~_{class(x)}(y) for all y  -> n x n

    def dep(R):
        G = np.where(R >= lam, R, 0.0)
        inc = (G <= Dt_own_rows + 1e-7).mean(axis=1)
        return float(np.mean(inc >= alpha))

    def score(state, a):
        if a is None:
            return 0.0, None
        R = Ra(a) if state is None else np.minimum(state, Ra(a))
        return dep(R), R
    return _greedy(score, d, 0.0)


# ---------------------------------------------------------------------------- HANDI (NDI)
def handi_reduce(X, y, delta=0.2, eta=0.001):
    n, d = X.shape
    Xf = X.astype(np.float32)
    M = lambda a: _col(Xf, a) <= delta             # per-attribute crisp relation, n x n
    RD = y[:, None] == y[None, :]

    def cond_entropy(Mb):
        return float(np.log(Mb.sum() / max((Mb & RD).sum(), 1)))

    def score(state, a):
        if a is None:
            return -cond_entropy(np.ones((n, n), bool)), None
        Mb = M(a) if state is None else (state & M(a))
        return -cond_entropy(Mb), Mb               # maximise -H(D|B): gain = SIG
    return _greedy(score, d, eta)


# ---------------------------------------------------------------------------- FAR_FIE
def fie_reduce(X, y, w=0.4):
    n, d = X.shape
    Xf = X.astype(np.float32)
    Ra = lambda a: np.maximum(0.0, 1.0 - _col(Xf, a) / w).astype(np.float32)
    same = (y[:, None] == y[None, :]).astype(np.float32)

    def cond_entropy(R):
        num = (R * same).sum(1)
        den = R.sum(1)
        return float(-np.mean(np.log(np.maximum(num, EPS) / np.maximum(den, EPS))))

    def score(state, a):
        if a is None:
            return -cond_entropy(np.ones((n, n), np.float32)), None
        R = Ra(a) if state is None else np.minimum(state, Ra(a))
        return -cond_entropy(R), R
    return _greedy(score, d, 0.0)


# ---------------------------------------------------------------------------- FS_NDEM (NDER)
def nder_reduce(X, y, delta=0.14):
    n, d = X.shape
    Xf = X.astype(np.float32)
    M = lambda a: _col(Xf, a) <= delta
    cls = np.unique(y)
    onehot = (y[:, None] == cls[None, :])
    own = np.searchsorted(cls, y)

    def nrr(Mb):
        counts = Mb.astype(np.int32) @ onehot.astype(np.int32)        # n x r class counts in neighborhood
        own_c = counts[np.arange(n), own]
        return float(np.mean(own_c >= counts.max(1)))                  # ties count as correct

    def score(state, a):
        if a is None:
            return nrr(np.ones((n, n), bool)), None
        Mb = M(a) if state is None else (state & M(a))
        return nrr(Mb), Mb
    return _greedy(score, d, 0.0)


# ---------------------------------------------------------------------------- FRDMAR
def frdmar_reduce(X, y):
    n, d = X.shape
    Xf = X.astype(np.float32)
    Sim = 1.0 - _col(Xf, 0)                        # R_k = 1 - |xi - xj|, min over attributes
    for a in range(1, d):
        np.minimum(Sim, 1.0 - _col(Xf, a), out=Sim)
    diff_cls = y[:, None] != y[None, :]
    thr = np.where(diff_cls, Sim, -np.inf).max(axis=1)          # max_{u not in [xi]} Sim(xi,u) = 1 - lambda(xi)
    I, J = np.where(diff_cls)
    C = np.empty((len(I), d), bool)                              # discernibility entries, pairs x d
    t = thr[I] + 1e-7
    for a in range(d):
        C[:, a] = (1.0 - np.abs(Xf[I, a] - Xf[J, a])) <= t
    C = np.unique(C, axis=0)                                     # identical entries add nothing
    alive = np.ones(len(C), bool)
    single = C.sum(1) == 1
    core = sorted(set(np.where(C[single])[1].tolist()))
    red = list(core)
    if red:
        alive &= ~C[:, red].any(1)
    while alive.any():
        freq = C[alive].sum(0)
        freq[red] = -1
        a = int(np.argmax(freq))
        red.append(a)
        alive &= ~C[:, a]
    for a in list(reversed(red)):                                # Step 8: remove redundant attributes
        trial = [b for b in red if b != a]
        if trial and C[:, trial].any(1).all():
            red = trial
    return red if KMAX is None else red[:KMAX]


# ---------------------------------------------------------------------------- FRFS
def frfs_reduce(X, y):
    """FRFS exactly as fuzzy-rough-learn 0.2.2 builds it (FRFS._construct, default settings), with one
    guard added: the search also ends when no attribute is left. The library keeps adding attributes while
    the positive region is below that of all attributes; when rounding keeps it a hair below even after
    every attribute is in, the library re-selects its last attribute and stops with a KeyError. With the
    guard that search ends with all attributes, as FRFS intends; every other search is unchanged."""
    from frlearn.feature_preprocessors import FRFS
    from frlearn.statistics.feature_preprocessors import Standardiser
    frfs = FRFS()
    X_scaled = Standardiser()(X)(X)
    R_a = np.minimum(np.maximum(1 - np.abs(X_scaled[:, None, :] - X_scaled), 0), y[:, None, None] != y[:, None])
    POS_A_size = frfs._POS_size(R_a)
    selected = np.full(X.shape[-1], False)
    remaining = set(range(X.shape[-1]))
    best_size = 0
    while remaining and best_size < POS_A_size:
        best_size, new_attribute = 0, None
        for i in remaining:
            candidate = selected.copy()
            candidate[i] = True
            candidate_size = frfs._POS_size(R_a[..., candidate])
            if candidate_size > best_size:
                best_size, new_attribute = candidate_size, i
        if new_attribute is None:          # no attribute raises the positive region above 0
            break
        selected[new_attribute] = True
        remaining.remove(new_attribute)
    sel = [int(i) for i in np.where(selected)[0]]
    return sel if KMAX is None else sel[:KMAX]


BASELINES = {
    "FNRS":    (fnrs_reduce,   [dict(lam=l, alpha=a) for l in (0.1, 0.3, 0.5) for a in (0.5, 0.75, 1.0)]),
    "HANDI":   (handi_reduce,  [dict(delta=v) for v in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)]),
    "FAR_FIE": (fie_reduce,    [dict(w=v) for v in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)]),
    "FS_NDEM": (nder_reduce,   [dict(delta=v) for v in (0.04, 0.06, 0.08, 0.1, 0.14, 0.2, 0.3, 0.4)]),
    "FRDMAR":  (frdmar_reduce, [dict()]),
    "FRFS":    (frfs_reduce,   [dict()]),
}
