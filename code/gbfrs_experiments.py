"""
gbfrs_experiments.py
Usage:  python gbfrs_experiments.py A     (authors' protocol, as in the released GBFRS.py)
        SHUFFLE=1 python gbfrs_experiments.py A   (same, with shuffled CV folds)
        python gbfrs_experiments.py B     (leakage-free nested protocol)

Protocol A  (reproduces what the official script does)
  - label noise injected into the WHOLE dataset (authors' routine), 5 noise seeds
  - min-max scaling and feature selection on the whole (noisy) dataset
  - purity T swept over 0.95, 0.90, ..., 0.60 (official loop i = 1..8)
  - kNN (k = 5) scored by cross_val_score(cv=5) on the selected features
  - T with the highest mean CV accuracy is reported (selection by the test score)
  A_code : test folds carry the noisy labels (what the released code computes)
  A_text : test folds carry the clean labels (what the paper's text says)

Protocol B  (leakage-free)
  - repeated stratified 5-fold CV (2 repeats), outer test fold untouched
  - scaler fitted on the training fold; noise injected into training labels only
  - T chosen by inner 3-fold CV on the (noisy) training fold
  - selection on the training fold with that T; kNN-5 trained on noisy labels,
    tested on the clean outer fold
Methods: ALL (no selection), FRS_point, GBFRS_code, GBFRS_paper
"""
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gbfrs_lib as G

NOISE = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
PURITY = [round(1 - i * 0.05, 2) for i in range(1, 9)]          # 0.95 ... 0.60
SELECTORS = {"FRS_point": G.frs_point_reduce,
             "GBFRS_code": G.gbfrs_code_reduce,
             "GBFRS_paper": G.gbfrs_paper_reduce}
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
SHUFFLE = os.environ.get("SHUFFLE", "0") == "1"


def knn():
    return KNeighborsClassifier(n_neighbors=5)


# --------------------------------------------------------------------- protocol A
def run_A(name, rate, seed):
    X, y = G.load_dataset(name)
    Xs = G.minmax_fit(X)(X)
    yn = G.add_label_noise(y, rate, np.random.RandomState(1000 + seed))
    if SHUFFLE:   # fairer variant: folds shuffled (the official cv=5 is unshuffled on np.unique-sorted rows)
        cv = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(Xs, yn))
    else:
        cv = list(StratifiedKFold(n_splits=5).split(Xs, yn))   # sklearn default: no shuffle
    rows = []

    def score(sel):
        acc_code, acc_text = [], []
        for tr, te in cv:
            m = knn().fit(Xs[tr][:, sel], yn[tr])
            p = m.predict(Xs[te][:, sel])
            acc_code.append(np.mean(p == yn[te]))
            acc_text.append(np.mean(p == y[te]))
        return np.array(acc_code), np.array(acc_text)

    all_sel = list(range(X.shape[1]))
    c, t = score(all_sel)
    rows.append(dict(method="ALL", T=np.nan, nfeat=len(all_sel), code=c.mean(), code_sd=c.std(ddof=1),
                     text=t.mean(), text_sd=t.std(ddof=1)))
    for meth, fn in SELECTORS.items():
        grid = [None] if meth == "FRS_point" else PURITY
        for T in grid:
            sel = fn(Xs, yn, T, np.random.RandomState(seed))
            c, t = score(sel)
            rows.append(dict(method=meth, T=T, nfeat=len(sel), code=c.mean(), code_sd=c.std(ddof=1),
                             text=t.mean(), text_sd=t.std(ddof=1), sel=" ".join(map(str, sel))))
    for r in rows:
        r.update(dataset=name, noise=rate, seed=seed)
    return rows


# --------------------------------------------------------------------- protocol B
def run_B(name, rate, rep, fold, tr, te):
    X, y = G.load_dataset(name)
    sc = G.minmax_fit(X[tr])
    Xtr, Xte = sc(X[tr]), sc(X[te])
    ytr = G.add_label_noise(y[tr], rate, np.random.RandomState(7919 * rep + 31 * fold + int(rate * 100)))
    yte = y[te]                                         # clean
    rng_seed = 100 * rep + fold
    rows = []
    m = knn().fit(Xtr, ytr)
    rows.append(dict(method="ALL", T=np.nan, nfeat=X.shape[1], acc=np.mean(m.predict(Xte) == yte)))
    inner = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=rng_seed).split(Xtr, ytr))
    for meth, fn in SELECTORS.items():
        grid = [None] if meth == "FRS_point" else PURITY
        if len(grid) > 1:
            best_T, best_s = None, -1
            for T in grid:
                s = []
                for itr, ite in inner:
                    sel = fn(Xtr[itr], ytr[itr], T, np.random.RandomState(rng_seed))
                    mm = knn().fit(Xtr[itr][:, sel], ytr[itr])
                    s.append(np.mean(mm.predict(Xtr[ite][:, sel]) == ytr[ite]))
                if np.mean(s) > best_s:
                    best_s, best_T = np.mean(s), T
        else:
            best_T = grid[0] if grid[0] is not None else None
        sel = fn(Xtr, ytr, best_T, np.random.RandomState(rng_seed))
        mm = knn().fit(Xtr[:, sel], ytr)
        rows.append(dict(method=meth, T=best_T, nfeat=len(sel), acc=np.mean(mm.predict(Xte[:, sel]) == yte),
                         sel=" ".join(map(str, sel))))
    for r in rows:
        r.update(dataset=name, noise=rate, rep=rep, fold=fold)
    return rows


if __name__ == "__main__":
    proto = sys.argv[1]
    n_jobs = int(os.environ.get("NJOBS", "2"))
    t0 = time.time()
    if proto == "A":
        jobs = [delayed(run_A)(d, r, s) for d in G.DATASETS for r in NOISE for s in range(5)]
        res = Parallel(n_jobs=n_jobs, verbose=0)(jobs)
        df = pd.DataFrame([row for rr in res for row in rr])
        df.to_csv(f"{OUT}/protoA{'_shuffled' if SHUFFLE else ''}_all_runs.csv", index=False)
    else:
        jobs = []
        for d in G.DATASETS:
            X, y = G.load_dataset(d)
            cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=2026)
            for k, (tr, te) in enumerate(cv.split(X, y)):
                rep, fold = divmod(k, 5)
                for r in NOISE:
                    jobs.append(delayed(run_B)(d, r, rep, fold, tr, te))
        res = Parallel(n_jobs=n_jobs, verbose=0)(jobs)
        df = pd.DataFrame([row for rr in res for row in rr])
        df.to_csv(f"{OUT}/protoB_all_folds.csv", index=False)
    print(f"protocol {proto}: {len(df)} rows in {time.time() - t0:.0f} s")
