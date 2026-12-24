"""
gbfrs_lib.py
Reproduction library for:
  S. Xia, X. Lian, B. Sang, G. Wang, X. Gao,
  "GBFRS: Robust Fuzzy Rough Sets via Granular-ball Computing" (arXiv 2501.18413).

Contains
  1. load_dataset()        : the 9 obtainable benchmark tables, encoded and de-duplicated
  2. add_label_noise()     : the authors' own noise routine (recreat_data_addnoisy), seeded
  3. gbfrs_code_reduce()   : faithful port of attribute_reduce() from the official GBFRS.py
  4. gbfrs_paper_reduce()  : GBFRS as printed (Algorithm 1, Eqs. 9, 13, C = |B|)
  5. frs_point_reduce()    : the same dependency on single points (Theorem 1 limit,
                             i.e. classical point-based fuzzy rough forward search)
"""
import os
import re
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer

DATA_DIR = os.environ.get("GBFRS_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))

# ----------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------
def _read_arff(path):
    """Minimal ARFF reader: numeric and nominal attributes, '?' as missing."""
    names, kinds, rows, in_data = [], [], [], False
    with open(path, encoding="latin-1") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("%"):
                continue
            low = s.lower()
            if in_data:
                rows.append([v.strip().strip("'\"") for v in re.split(r",(?=(?:[^']*'[^']*')*[^']*$)", s)])
            elif low.startswith("@attribute"):
                m = re.match(r"@attribute\s+('[^']*'|\"[^\"]*\"|\S+)\s+(.*)", s, re.I)
                names.append(m.group(1).strip("'\""))
                kinds.append("nominal" if m.group(2).strip().startswith("{") else "numeric")
            elif low.startswith("@data"):
                in_data = True
    df = pd.DataFrame(rows, columns=names).replace("?", np.nan)
    return df, kinds


def _encode(df, kinds, target):
    """Numeric columns as float, nominal columns as category codes; missing -> column mode."""
    X = pd.DataFrame(index=df.index)
    for c, k in zip(df.columns, kinds):
        if c == target:
            continue
        if k == "numeric":
            X[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            X[c] = df[c].astype("category").cat.codes.replace(-1, np.nan).astype(float)
    X = X.fillna(X.mode().iloc[0])
    return X.values.astype(float), df[target].values


def load_dataset(name):
    """Return X (n x d, float), y (n,, ints 1..k). Rows de-duplicated on (X, y)."""
    if name == "zoo":
        df, k = _read_arff(f"{DATA_DIR}/zoo.arff")
        df, k = df.drop(columns=["animal"]), [kk for c, kk in zip(df.columns, k) if c != "animal"]
        X, y = _encode(df, k, "type")
    elif name == "lymphography":     # authors' own file (GBRS repository): label in column 0, original codes
        t = pd.read_csv(f"{DATA_DIR}/lymphography_authors.csv", header=None).values.astype(float)
        X, y = t[:, 1:], t[:, 0]
    elif name == "primary-tumor":
        df, k = _read_arff(f"{DATA_DIR}/g_renatopp_arff-datasets_master_classification_primary.tumor.arff")
        X, y = _encode(df, k, "class")
    elif name == "balance-scale":     # the paper's "backup-large": 625 x 4 matches balance-scale
        df, k = _read_arff(f"{DATA_DIR}/g_renatopp_arff-datasets_master_classification_balance.scale.arff")
        X, y = _encode(df, k, "class")
    elif name == "iono":
        df, k = _read_arff(f"{DATA_DIR}/ionosphere.arff"); X, y = _encode(df, k, "class")
    elif name == "Diabetes":
        df, k = _read_arff(f"{DATA_DIR}/diabetes.arff"); X, y = _encode(df, k, "class")
    elif name == "wdbc":
        b = load_breast_cancer(); X, y = b.data.astype(float), b.target
    elif name == "audit_risk":
        df = pd.read_csv(f"{DATA_DIR}/g_ParthRaj22_Fraudulent-Firm-Classification_master_audit_risk.csv")
        # LOCATION_ID is an identifier; Audit_Risk is the continuous score from which Risk is derived
        y = df["Risk"].values
        X = df.drop(columns=["LOCATION_ID", "Audit_Risk", "Risk"]).apply(pd.to_numeric, errors="coerce")
        X = X.fillna(X.median()).values.astype(float)
    elif name == "wine":
        df, k = _read_arff(f"{DATA_DIR}/wine.arff")
        tgt = [c for c in df.columns if c.lower() in ("class", "type")][0]
        X, y = _encode(df, k, tgt)
    elif name in DATASETS_EXTRA:      # UCI tables cleaned by code/prepare_uci_extra.py (label in last column)
        t = pd.read_csv(f"{DATA_DIR}/uci_extra/{name}.csv", header=None).values.astype(float)
        X, y = t[:, :-1], t[:, -1]
    else:
        raise ValueError(name)
    _, y = np.unique(y.astype(str), return_inverse=True)
    y = y + 1                                   # labels 1..k (the official split code tests "== 1")
    Z = np.unique(np.column_stack([X, y]), axis=0)  # de-duplicate, as the official script does
    return Z[:, :-1], Z[:, -1].astype(int)


DATASETS = ["zoo", "lymphography", "primary-tumor", "balance-scale", "iono",
            "Diabetes", "wdbc", "audit_risk", "wine"]
DATASETS_EXTRA = ["sonar", "libras", "musk1", "arrhythmia", "hillvalley606"]


def minmax_fit(Xtr):
    lo, hi = Xtr.min(0), Xtr.max(0)
    rng = np.where(hi - lo > 0, hi - lo, 1.0)
    return lambda X: np.clip((X - lo) / rng, 0.0, 1.0)


# ----------------------------------------------------------------------------
# 2. Label noise: the authors' recreat_data_addnoisy(), made reproducible
# ----------------------------------------------------------------------------
def add_label_noise(y, rate, rng):
    y = np.asarray(y).copy()
    if rate <= 0:
        return y
    n_total = int(len(y) * rate)
    labs = np.unique(y)
    y0 = y.copy()
    for lab in labs:
        n_change = int(n_total * (y0 == lab).sum() / len(y0))
        if n_change == 0:
            continue
        idx = rng.choice(np.where(y0 == lab)[0], size=n_change, replace=False)
        others = labs[labs != lab]
        y[idx] = rng.choice(others, size=n_change)
    return y


# ----------------------------------------------------------------------------
# Granular-ball generation (shared by both GBFRS variants; follows the official code)
# ----------------------------------------------------------------------------
def _purity(yb):
    c = Counter(yb.tolist()); lab = max(c, key=c.get)
    return lab, c[lab] / len(yb)


def _split2(Xb, yb):
    """split_2balls(): 2-means seeded with the min-row-sum sample of label 1 and of the rest."""
    if len(set(yb.tolist())) <= 1:
        return None
    s = Xb.sum(1)
    one, rest = np.where(yb == 1)[0], np.where(yb != 1)[0]
    ti1 = one[np.argmin(s[one])] if len(one) else -1      # official code falls back to row -1
    ti0 = rest[np.argmin(s[rest])]
    ini = Xb[[ti0, ti1], :]
    if np.allclose(ini[0], ini[1]):
        return None
    lab = KMeans(n_clusters=2, init=ini, n_init=1).fit(Xb).labels_
    if len(set(lab.tolist())) < 2:
        return None
    return [np.where(lab == 0)[0], np.where(lab == 1)[0]]


def _overlap_resolve(balls, X, y):
    """overlap_resolve(): split heterogeneous overlapping balls until none overlap."""
    final, queue = [], [balls]
    while queue:
        gl = queue.pop(0)
        if not gl:
            continue
        C = np.array([X[b].mean(0) for b in gl])
        R = np.array([np.linalg.norm(X[b] - X[b].mean(0), axis=1).mean() for b in gl])
        L = np.array([_purity(y[b])[0] for b in gl])
        D = np.linalg.norm(C[:, None] - C[None], axis=2)
        ov = (D < R[:, None] + R[None]) & (L[:, None] != L[None])
        np.fill_diagonal(ov, False)
        bad = np.where(ov.any(1))[0]
        bad_set = set(bad.tolist())
        final.extend([b for i, b in enumerate(gl) if i not in bad_set])
        # connected components of the overlap graph (official code: Floyd-Warshall reachability);
        # each component's split pieces are re-checked only among themselves
        comps, seen = [], set()
        for s in bad:
            if s in seen:
                continue
            stack, comp = [s], []
            seen.add(s)
            while stack:
                u = stack.pop(); comp.append(u)
                for v in np.where(ov[u] | ov[:, u])[0]:
                    if v not in seen:
                        seen.add(v); stack.append(v)
            comps.append(sorted(comp))
        for comp in comps:
            nxt = []
            for i in comp:
                b = gl[i]
                if len(b) == 1:
                    final.append(b); continue
                lab = KMeans(n_clusters=2, random_state=5, n_init=1).fit(X[b]).labels_
                p0, p1 = b[lab == 0], b[lab == 1]
                if len(p0) == 0 or len(p1) == 0:
                    final.append(b)
                else:
                    nxt.extend([p0, p1])
            queue.append(nxt)
    return final


def generate_balls(X, y, purity, rng):
    """Initial sqrt(n_c)-per-class k-means, purity-driven 2-splits, overlap splitting.
    Returns list of index arrays."""
    init = []
    for lab in np.unique(y):
        idx = np.where(y == lab)[0]
        k = int(np.sqrt(len(idx)))
        if k > 0:
            init.extend(rng.choice(idx, size=k, replace=False).tolist())
    ini = X[init]
    km = KMeans(n_clusters=len(ini), init=ini, n_init=1).fit(X)   # duplicates kept, as official
    balls = [np.where(km.labels_ == c)[0] for c in range(len(ini))]
    balls = [b for b in balls if len(b)]
    i = 0
    while i < len(balls):
        b = balls[i]
        if _purity(y[b])[1] < purity and len(b) > 1:
            parts = _split2(X[b], y[b])
            if parts is not None:
                balls[i] = b[parts[0]]; balls.append(b[parts[1]]); continue
        i += 1
    return _overlap_resolve(balls, X, y)


def _ball_stats(balls, X, y):
    C = np.array([X[b].mean(0) for b in balls])
    L = np.array([_purity(y[b])[0] for b in balls])
    W = np.array([len(b) for b in balls], float) / len(y)
    return C, L, W


# ----------------------------------------------------------------------------
# 3. GBFRS exactly as the released code computes it
# ----------------------------------------------------------------------------
def _code_measure(D, L, W, nB):
    keys = list(dict.fromkeys(L.tolist()))
    if len(keys) == 1:
        return 0.0
    tot = 0.0
    for c in keys:
        F = np.where((L != c)[None, :], D, np.inf)   # mask over columns, as in the code
        nd, ci = F.min(1), F.argmin(1)
        wn = W[ci]
        tot += nd.max() * wn[np.argmax(wn)]
    return tot / np.sqrt(nB)


KMAX = None   # cap on the search length (None = all features); set by the runner for wide data


def forward_search(C, L, W, measure):
    d = C.shape[1]
    sel, rest, best = [], list(range(d)), -np.inf
    D2 = np.zeros((len(C), len(C)))
    while rest and (KMAX is None or len(sel) < KMAX):
        cand = []
        for a in rest:
            Da = D2 + (C[:, a][:, None] - C[:, a][None, :]) ** 2
            cand.append(measure(np.sqrt(Da), L, W, len(sel) + 1))
        j = int(np.argmax(cand))
        if cand[j] > best:
            best = cand[j]; a = rest[j]
            D2 = D2 + (C[:, a][:, None] - C[:, a][None, :]) ** 2
            sel.append(a); rest.remove(a)
        else:
            break
    return sel


def gbfrs_code_reduce(X, y, purity, rng):
    C, L, W = _ball_stats(generate_balls(X, y, purity, rng), X, y)
    return forward_search(C, L, W, _code_measure)


# ----------------------------------------------------------------------------
# 4. GBFRS as printed: Eq. (9) lower approximation, Eq. (13) weighted dependency, C = |B|
# ----------------------------------------------------------------------------
def _paper_measure(D, L, W, nB):
    F = np.where(L[:, None] != L[None, :], D, np.inf)   # nearest ball of another class
    m = F.min(1)
    m[~np.isfinite(m)] = 0.0
    return float(np.sum(W * m / np.sqrt(nB)))


def gbfrs_paper_reduce(X, y, purity, rng):
    C, L, W = _ball_stats(generate_balls(X, y, purity, rng), X, y)
    return forward_search(C, L, W, _paper_measure)


# ----------------------------------------------------------------------------
# 5. Point-based limit (every ball = one sample, Theorem 1)
# ----------------------------------------------------------------------------
def frs_point_reduce(X, y, purity=None, rng=None):
    W = np.full(len(y), 1.0 / len(y))
    return forward_search(X, np.asarray(y), W, _paper_measure)
