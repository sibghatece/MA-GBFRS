"""
gbrs_lib.py  -  Granular-ball rough set (GBRS / GBNRS) feature selection

Xia, Wang, Wang, Ding, Gao, Yu, Zhai, Chen, "GBRS: A Unified Granular-Ball Learning Model of Pawlak
Rough Set and Neighborhood Rough Set", IEEE TNNLS 36(1) (2025) 1719-1733, doi:10.1109/TNNLS.2023.3325199
(arXiv:2201.03349v4). Written from the paper (Algorithm 1 and Section III-C):

  granulation     the whole training set is one ball; a ball whose purity is below 1 and whose size is
                  above LBS is split by k-means into k balls, k = number of labels in it, started from
                  the lowest-index sample of each label (the paper's rule for removing randomness);
                  repeat until no ball changes.
  overlap         two balls of different majority labels overlap when ||c_i - c_j|| < r_i + r_j; the
                  larger one is split as above (2-means when it is pure), until no such pair remains or
                  no overlapping ball can be split (size <= LBS).
                  center = member mean, radius = mean member distance (the form the authors' GBFRS code
                  uses; the GBRS text does not print the radius).
  positive region samples in balls of purity 1; dependency = |POS| / |U|.
  search          Pawlak forward search: add the attribute with the largest dependency while it rises.
  parameter       LBS, which the paper tunes from 2 up to 2|A|; here the grid {2,4,6,8,12,16,24,32}
                  cut at 2|A|.

The balls are rebuilt for every candidate subset, as the paper's Fig. 3 describes.
"""
import numpy as np

KMAX = None   # cap on the number of selected attributes; set by the runner for wide data


def _kmeans(Xb, init, iters=20):
    C = init.copy()
    for _ in range(iters):
        d2 = ((Xb[:, None, :] - C[None, :, :]) ** 2).sum(2)
        lab = d2.argmin(1)
        newC = np.array([Xb[lab == k].mean(0) if np.any(lab == k) else C[k] for k in range(len(C))])
        if np.allclose(newC, C):
            break
        C = newC
    return lab


def _split(idx, X, y):
    """Split one ball (array of sample indices) into sub-balls; None if it cannot be split."""
    yb = y[idx]
    labs = np.unique(yb)
    if len(labs) >= 2:
        seeds = [idx[np.where(yb == l)[0][0]] for l in labs]        # lowest index of each label
    else:
        if len(idx) < 2:
            return None
        seeds = [idx[0], idx[np.argmax(((X[idx] - X[idx[0]]) ** 2).sum(1))]]
    lab = _kmeans(X[idx], X[seeds])
    parts = [idx[lab == k] for k in range(len(seeds)) if np.any(lab == k)]
    return parts if len(parts) > 1 else None


def _stats(idx, X, y):
    c = X[idx].mean(0)
    r = np.sqrt(((X[idx] - c) ** 2).sum(1)).mean()
    vals, cnt = np.unique(y[idx], return_counts=True)
    return c, r, vals[cnt.argmax()], cnt.max() / len(idx)


def granulate(X, y, lbs):
    balls = [np.arange(len(y))]
    changed = True
    while changed:                                                  # Algorithm 1, steps 2-12
        changed, nxt = False, []
        for b in balls:
            pur = np.unique(y[b]).size == 1
            parts = None if (pur or len(b) <= lbs) else _split(b, X, y)
            if parts is None:
                nxt.append(b)
            else:
                nxt.extend(parts); changed = True
        balls = nxt
    for _ in range(10 * len(y)):                                    # steps 13-24, overlap removal
        st = [_stats(b, X, y) for b in balls]
        C = np.array([s[0] for s in st]); R = np.array([s[1] for s in st]); L = np.array([s[2] for s in st])
        D = np.sqrt(((C[:, None, :] - C[None, :, :]) ** 2).sum(2))
        ov = (D < R[:, None] + R[None, :]) & (L[:, None] != L[None, :])
        np.fill_diagonal(ov, False)
        cand = sorted((i for i in np.where(ov.any(1))[0] if len(balls[i]) > lbs),
                      key=lambda k: -len(balls[k]))                 # larger balls first
        done = False
        for i in cand:
            parts = _split(balls[i], X, y)
            if parts is not None:
                balls = balls[:i] + balls[i + 1:] + parts
                done = True
                break
        if not done:
            break
    return balls


def dependency(X, y, lbs):
    return sum(len(b) for b in granulate(X, y, lbs) if np.unique(y[b]).size == 1) / len(y)


def gbrs_reduce(X, y, lbs=4):
    n, d = X.shape
    sel, rest, cur = [], list(range(d)), 0.0
    while rest and (KMAX is None or len(sel) < KMAX):
        best = max(((dependency(X[:, sel + [a]], y, lbs), a) for a in rest), key=lambda t: (t[0], -t[1]))
        if best[0] > cur + 1e-12:
            cur = best[0]; sel.append(best[1]); rest.remove(best[1])
        else:
            break
    return sel


def grid(d):
    return [dict(lbs=v) for v in (2, 4, 6, 8, 12, 16, 24, 32) if v <= max(2, 2 * d)]
