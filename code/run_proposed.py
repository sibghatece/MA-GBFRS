"""
run_proposed.py
2 x 2 x 2 ablation of the three proposed changes under the leakage-free protocol B
(same outer folds, same training-label noise seeds and same inner CV as gbfrs_experiments.py B).
Output: protoB_ablation_folds.csv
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


def knn():
    return KNeighborsClassifier(n_neighbors=5)


def run_fold(name, rate, rep, fold, tr, te):
    warnings.filterwarnings("ignore")
    X, y = G.load_dataset(name)
    sc = G.minmax_fit(X[tr])
    Xtr, Xte = sc(X[tr]), sc(X[te])
    ytr = G.add_label_noise(y[tr], rate, np.random.RandomState(7919 * rep + 31 * fold + int(rate * 100)))
    yte = y[te]
    seed = 100 * rep + fold
    inner = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=seed).split(Xtr, ytr))
    rows = []
    m = knn().fit(Xtr, ytr)
    rows.append(dict(method="ALL", T=np.nan, nfeat=X.shape[1], acc=np.mean(m.predict(Xte) == yte), sec=0.0))
    for name_v, fn in P.VARIANTS.items():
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
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=2026)
        for k, (tr, te) in enumerate(cv.split(X, y)):
            rep, fold = divmod(k, 5)
            for r in NOISE:
                jobs.append(delayed(run_fold)(d, r, rep, fold, tr, te))
    res = Parallel(n_jobs=int(os.environ.get("NJOBS", "2")))(jobs)
    df = pd.DataFrame([row for rr in res for row in rr])
    df.to_csv(f"{RES}/protoB_ablation_folds.csv", index=False)
    print(f"{len(df)} rows in {time.time() - t0:.0f} s")
