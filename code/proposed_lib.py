"""
proposed_lib.py
Three changes to GBFRS, each switchable so every combination can be tested:

  G  granulation   'T'   : official purity-threshold splitting + overlap splitting (T tuned)
                   'sig' : split a ball only if a G-test (alpha = 0.05) finds that the two
                           2-means children differ in label make-up; no T, no overlap splitting;
                           multi-class-safe seeding (majority-class mean vs the rest)
  M  measure       'paper': Eq. (9)/(13): w_j * min_i d_ij / sqrt(|B|)
                   'ratio': w_j * p_j * min_i d_ij / (d_ij + r_i + r_j)
                            (i over balls of another class; r = mean member distance to centre
                             in the current subspace; p_j = ball purity)
  S  stopping      'first': stop at the first step where the dependency does not rise (paper)
                   'path' : rank all features greedily, keep the prefix with the highest
                            dependency on the whole path
"""
import numpy as np
from collections import Counter
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
import gbfrs_lib as G

ALPHA = 0.05
KMAX = None       # cap on the search length (None = all features); set by the runner for wide data


# ------------------------------------------------------------------ granulation 'sig'
def _split_sig(Xb, yb):
    labs, cnt = np.unique(yb, return_counts=True)
    if len(labs) < 2 or len(yb) < 4:
        return None
    maj = labs[np.argmax(cnt)]
    ini = np.vstack([Xb[yb == maj].mean(0), Xb[yb != maj].mean(0)])
    if np.allclose(ini[0], ini[1]):
        return None
    lab = KMeans(n_clusters=2, init=ini, n_init=1).fit(Xb).labels_
    if len(set(lab.tolist())) < 2:
        return None
    tab = np.array([[np.sum((lab == c) & (yb == l)) for l in labs] for c in (0, 1)])
    tab = tab[:, tab.sum(0) > 0]
    if tab.shape[1] < 2:
        return None
    p = chi2_contingency(tab, lambda_="log-likelihood")[1]
    if p >= ALPHA:
        return None
    return [np.where(lab == 0)[0], np.where(lab == 1)[0]]


def generate_balls_sig(X, y, rng):
    init = []
    for lab in np.unique(y):
        idx = np.where(y == lab)[0]
        k = int(np.sqrt(len(idx)))
        if k > 0:
            init.extend(rng.choice(idx, size=k, replace=False).tolist())
    km = KMeans(n_clusters=len(init), init=X[init], n_init=1).fit(X)
    balls = [np.where(km.labels_ == c)[0] for c in range(len(init))]
    balls = [b for b in balls if len(b)]
    i = 0
    while i < len(balls):
        b = balls[i]
        parts = _split_sig(X[b], y[b])
        if parts is not None:
            balls[i] = b[parts[0]]; balls.append(b[parts[1]]); continue
        i += 1
    return balls


# ------------------------------------------------------------------ forward search
def _select(X, y, balls, measure, stop):
    m, d = len(balls), X.shape[1]
    owner = np.empty(len(y), int)
    for j, b in enumerate(balls):
        owner[b] = j
    C = np.array([X[b].mean(0) for b in balls])
    L = np.array([Counter(y[b].tolist()).most_common(1)[0][0] for b in balls])
    P = np.array([Counter(y[b].tolist()).most_common(1)[0][1] / len(b) for b in balls])
    W = np.array([len(b) for b in balls], float) / len(y)
    nb = np.bincount(owner, minlength=m).astype(float)
    diff2 = (X - C[owner]) ** 2                       # member-to-centre, per feature
    other = L[:, None] != L[None, :]

    def dep(D2, S2, k):
        D = np.sqrt(D2)
        if measure == "paper":
            F = np.where(other, D, np.inf); mn = F.min(1); mn[~np.isfinite(mn)] = 0
            return float(np.sum(W * mn / np.sqrt(k)))
        R = np.bincount(owner, weights=np.sqrt(S2), minlength=m) / nb
        Q = D / (D + R[:, None] + R[None, :] + 1e-12)
        F = np.where(other, Q, np.inf); mn = F.min(1); mn[~np.isfinite(mn)] = 0
        return float(np.sum(W * P * mn))

    sel, rest = [], list(range(d))
    D2 = np.zeros((m, m)); S2 = np.zeros(len(y))
    path, best = [], -np.inf
    while rest and (KMAX is None or len(sel) < KMAX):
        vals = []
        for a in rest:
            vals.append(dep(D2 + (C[:, a][:, None] - C[:, a][None, :]) ** 2, S2 + diff2[:, a], len(sel) + 1))
        j = int(np.argmax(vals)); a = rest[j]
        if stop == "first" and vals[j] <= best:
            break
        best = max(best, vals[j])
        D2 = D2 + (C[:, a][:, None] - C[:, a][None, :]) ** 2; S2 = S2 + diff2[:, a]
        sel.append(a); rest.remove(a); path.append(vals[j])
    if stop == "path":
        k = int(np.argmax(path)) + 1
        return sel[:k]
    return sel


def make_selector(g, meas, stop):
    def fn(X, y, T, rng):
        balls = G.generate_balls(X, y, T, rng) if g == "T" else generate_balls_sig(X, y, rng)
        return _select(X, y, balls, meas, stop)
    fn.needs_T = (g == "T")
    return fn


VARIANTS = {f"G{g}_M{m}_S{s}": make_selector(g, m, s)
            for g in ("T", "sig") for m in ("paper", "ratio") for s in ("first", "path")}
# GT_Mpaper_Sfirst is GBFRS as printed; Gsig_Mratio_Spath is the full proposal


# ================================================================== G rework (round 2)
from scipy.stats import binomtest
from sklearn.neighbors import NearestNeighbors

T_FLOOR = 0.5      # a ball label must be a majority


def estimate_eta(X, y, k=5):
    """Leave-one-out k-NN label disagreement of the training fold:
    share of samples whose k nearest other samples vote for another label
    (label noise plus class overlap = impurity that splitting cannot remove)."""
    nn = NearestNeighbors(n_neighbors=min(k, len(y) - 1)).fit(X)
    idx = nn.kneighbors(return_distance=False)       # the sample itself is left out, also when other samples share its features
    pred = np.array([Counter(y[r].tolist()).most_common(1)[0][0] for r in idx])
    return float(np.mean(pred != y))


def t_hat(X, y):
    return float(np.clip(1.0 - estimate_eta(X, y), T_FLOOR, 1.0))


def _split_mc(Xb, yb):
    """2-means seeded with the majority-class mean and the rest (multi-class safe)."""
    labs, cnt = np.unique(yb, return_counts=True)
    if len(labs) < 2:
        return None
    maj = labs[np.argmax(cnt)]
    ini = np.vstack([Xb[yb == maj].mean(0), Xb[yb != maj].mean(0)])
    if np.allclose(ini[0], ini[1]):
        return None
    lab = KMeans(n_clusters=2, init=ini, n_init=1).fit(Xb).labels_
    if len(set(lab.tolist())) < 2:
        return None
    return [np.where(lab == 0)[0], np.where(lab == 1)[0]]


def generate_balls_estbin(X, y, rng, alpha=ALPHA):
    """Split a ball only if its purity is significantly below T_hat (one-sided binomial test),
    then the official overlap splitting."""
    T = t_hat(X, y)
    init = []
    for lab in np.unique(y):
        idx = np.where(y == lab)[0]
        k = int(np.sqrt(len(idx)))
        if k > 0:
            init.extend(rng.choice(idx, size=k, replace=False).tolist())
    km = KMeans(n_clusters=len(init), init=X[init], n_init=1).fit(X)
    balls = [np.where(km.labels_ == c)[0] for c in range(len(init))]
    balls = [b for b in balls if len(b)]
    i = 0
    while i < len(balls):
        b = balls[i]
        n_maj = Counter(y[b].tolist()).most_common(1)[0][1]
        if len(b) > 1 and n_maj < len(b) and T < 1.0:
            p = binomtest(n_maj, len(b), T, alternative="less").pvalue
            if p < alpha:
                parts = _split_mc(X[b], y[b])
                if parts is not None:
                    balls[i] = b[parts[0]]; balls.append(b[parts[1]]); continue
        i += 1
    return G._overlap_resolve(balls, X, y)


def make_selector_g2(kind, meas="ratio", stop="path"):
    def fn(X, y, T, rng):
        if kind == "est":
            balls = G.generate_balls(X, y, t_hat(X, y), rng)
        elif kind == "estbin":
            balls = generate_balls_estbin(X, y, rng)
        elif kind == "sigov":
            balls = G._overlap_resolve(generate_balls_sig(X, y, rng), X, y)
        else:
            raise ValueError(kind)
        return _select(X, y, balls, meas, stop)
    fn.needs_T = False
    return fn


VARIANTS_G2 = {"Gest_Mratio_Spath": make_selector_g2("est"),
               "Gestbin_Mratio_Spath": make_selector_g2("estbin"),
               "Gsigov_Mratio_Spath": make_selector_g2("sigov")}
