"""
run_g2.py  -  granulation rework (round 2)
Usage:  python run_g2.py dev       development: repeat 0 of the protocol-B folds (seed 2026), the
                                   three new G candidates only (the reference methods for these
                                   folds are already in protoB_ablation_folds.csv)
        python run_g2.py confirm   confirmation: 2 fresh repeats of stratified 5-fold (seed 777),
                                   never used during development; all key methods
Protocol B throughout: scaler on the training fold, noise in training labels only, T tuned by
inner 3-fold CV where a method needs it, kNN-5 tested on the clean outer fold.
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

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
sys.path.insert(0, HERE)
import gbfrs_lib as G
import proposed_lib as P

NOISE = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
PURITY = [round(1 - i * 0.05, 2) for i in range(1, 9)]
MODE = sys.argv[1]
if MODE == "dev":
    METHODS = dict(P.VARIANTS_G2)
    SEED, REPS, KEEP_REPS = 2026, 2, {0}
else:
    METHODS = {"GT_Mpaper_Sfirst": P.VARIANTS["GT_Mpaper_Sfirst"],        # GBFRS as printed
               "GT_Mratio_Spath": P.VARIANTS["GT_Mratio_Spath"],          # M + S, T tuned
               "Gsig_Mratio_Spath": P.VARIANTS["Gsig_Mratio_Spath"]}      # first G attempt
    METHODS.update(P.VARIANTS_G2)
    SEED, REPS, KEEP_REPS = 777, 2, {0, 1}


def knn():
    return KNeighborsClassifier(n_neighbors=5)


def run_fold(name, rate, rep, fold, tr, te):
    warnings.filterwarnings("ignore")
    X, y = G.load_dataset(name)
    sc = G.minmax_fit(X[tr])
    Xtr, Xte = sc(X[tr]), sc(X[te])
    ytr = G.add_label_noise(y[tr], rate, np.random.RandomState(7919 * rep + 31 * fold + int(rate * 100) + SEED))
    if SEED == 2026:   # identical noise to the earlier protocol-B runs on these folds
        ytr = G.add_label_noise(y[tr], rate, np.random.RandomState(7919 * rep + 31 * fold + int(rate * 100)))
    yte = y[te]
    seed = 100 * rep + fold
    inner = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=seed).split(Xtr, ytr))
    rows = []
    if MODE != "dev":
        m = knn().fit(Xtr, ytr)
        rows.append(dict(method="ALL", T=np.nan, nfeat=X.shape[1], acc=np.mean(m.predict(Xte) == yte), sec=0.0))
    for name_v, fn in METHODS.items():
        t0 = time.time()
        best_T = None
        if fn.needs_T:
            best_s = -1
            for T in PURITY:
                s = []
                for itr, ite in inner:
                    sel = fn(Xtr[itr], ytr[itr], T, np.random.RandomState(seed))
                    mm = knn().fit(Xtr[itr][:, sel], ytr[itr])
                    s.append(np.mean(mm.predict(Xtr[ite][:, sel]) == ytr[ite]))
                if np.mean(s) > best_s:
                    best_s, best_T = np.mean(s), T
        elif name_v.startswith("Gest"):
            best_T = P.t_hat(Xtr, ytr)
        sel = fn(Xtr, ytr, best_T, np.random.RandomState(seed))
        mm = knn().fit(Xtr[:, sel], ytr)
        rows.append(dict(method=name_v, T=best_T, nfeat=len(sel), acc=np.mean(mm.predict(Xte[:, sel]) == yte),
                         sec=time.time() - t0, sel=" ".join(map(str, sel))))
    for r in rows:
        r.update(dataset=name, noise=rate, rep=rep, fold=fold)
    return rows


if __name__ == "__main__":
    t0 = time.time()
    jobs = []
    for d in G.DATASETS:
        X, y = G.load_dataset(d)
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=REPS, random_state=SEED)
        for k, (tr, te) in enumerate(cv.split(X, y)):
            rep, fold = divmod(k, 5)
            if rep not in KEEP_REPS:
                continue
            for r in NOISE:
                jobs.append(delayed(run_fold)(d, r, rep, fold, tr, te))
    res = Parallel(n_jobs=int(os.environ.get("NJOBS", "2")))(jobs)
    df = pd.DataFrame([row for rr in res for row in rr])
    df.to_csv(f"{RES}/protoB_g2_{MODE}_folds.csv", index=False)
    print(f"{MODE}: {len(df)} rows in {time.time() - t0:.0f} s")
