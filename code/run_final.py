"""
run_final.py  -  final comparison table
All methods on the confirmation folds (repeated stratified 5-fold, 2 repeats, seed 777), 9 datasets,
label noise 0-30 % injected into training labels only, clean test folds, kNN (k = 5).
Every tunable parameter (GBFRS purity T, each baseline's radius / similarity width) is chosen by
inner 3-fold CV on the noisy training fold, from the grid in that method's own paper.
Resumable: each (dataset, noise, repeat, fold) job is saved to final_jobs/<key>.json.

Usage:  python run_final.py            run all missing jobs (NJOBS workers, default 2)
        python run_final.py collect    merge the saved jobs into final_all_folds.csv
"""
import os
import sys
import json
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
import baselines_lib as BL

JOBDIR = os.path.join(ROOT, "jobs", "final")
NOISE = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
PURITY = [round(1 - i * 0.05, 2) for i in range(1, 9)]
SEED, REPS = 777, 2


def _wrap_T(fn):
    return lambda X, y, T, rng: fn(X, y, T, rng)


# name -> (selector(X, y, param, rng), grid of params)
METHODS = {
    "GBFRS_code":  (lambda X, y, T, r: G.gbfrs_code_reduce(X, y, T, r), PURITY),
    "GBFRS":       (lambda X, y, T, r: P.VARIANTS["GT_Mpaper_Sfirst"](X, y, T, r), PURITY),
    "MS_tunedT":   (lambda X, y, T, r: P.VARIANTS["GT_Mratio_Spath"](X, y, T, r), PURITY),
    "Proposed":    (lambda X, y, T, r: P.VARIANTS_G2["Gestbin_Mratio_Spath"](X, y, None, r), [None]),
    "Gest":        (lambda X, y, T, r: P.VARIANTS_G2["Gest_Mratio_Spath"](X, y, None, r), [None]),
    "Gsigov":      (lambda X, y, T, r: P.VARIANTS_G2["Gsigov_Mratio_Spath"](X, y, None, r), [None]),
}
for _name, (_fn, _grid) in BL.BASELINES.items():
    METHODS[_name] = ((lambda f: (lambda X, y, p, r: f(X, y, **p)))(_fn), _grid)


def knn():
    return KNeighborsClassifier(n_neighbors=5)


def run_job(name, rate, rep, fold, tr, te):
    warnings.filterwarnings("ignore")
    key = f"{name}__n{int(round(rate * 100)):02d}__r{rep}__f{fold}"
    out = os.path.join(JOBDIR, key + ".json")
    if os.path.exists(out):
        return
    X, y = G.load_dataset(name)
    sc = G.minmax_fit(X[tr])
    Xtr, Xte = sc(X[tr]), sc(X[te])
    ytr = G.add_label_noise(y[tr], rate, np.random.RandomState(7919 * rep + 31 * fold + int(rate * 100) + SEED))
    yte = y[te]
    seed = 100 * rep + fold
    inner = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=seed).split(Xtr, ytr))
    rows = []
    m = knn().fit(Xtr, ytr)
    rows.append(dict(method="ALL", param="", nfeat=X.shape[1], acc=float(np.mean(m.predict(Xte) == yte)), sec=0.0))
    for mname, (fn, grid) in METHODS.items():
        t0 = time.time()
        best = grid[0]
        if len(grid) > 1:
            best_s = -1.0
            for p in grid:
                s = []
                for itr, ite in inner:
                    sel = fn(Xtr[itr], ytr[itr], p, np.random.RandomState(seed))
                    if not sel:
                        s.append(0.0); continue
                    mm = knn().fit(Xtr[itr][:, sel], ytr[itr])
                    s.append(np.mean(mm.predict(Xtr[ite][:, sel]) == ytr[ite]))
                if np.mean(s) > best_s:
                    best_s, best = float(np.mean(s)), p
        sel = fn(Xtr, ytr, best, np.random.RandomState(seed))
        if not sel:                                  # a selector returned nothing: fall back to all features
            sel = list(range(X.shape[1]))
        mm = knn().fit(Xtr[:, sel], ytr)
        rows.append(dict(method=mname, param=json.dumps(best), nfeat=len(sel),
                         acc=float(np.mean(mm.predict(Xte[:, sel]) == yte)), sec=time.time() - t0,
                         sel=" ".join(map(str, sel))))
    for r in rows:
        r.update(dataset=name, noise=rate, rep=rep, fold=fold)
    tmp = out + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(rows, fh)
    os.replace(tmp, out)


def all_jobs():
    jobs = []
    for d in G.DATASETS:
        X, y = G.load_dataset(d)
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=REPS, random_state=SEED)
        for k, (tr, te) in enumerate(cv.split(X, y)):
            rep, fold = divmod(k, 5)
            for r in NOISE:
                jobs.append((d, r, rep, fold, tr, te))
    return jobs


if __name__ == "__main__":
    os.makedirs(JOBDIR, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "collect":
        rows = []
        for f in sorted(os.listdir(JOBDIR)):
            if f.endswith(".json"):
                rows.extend(json.load(open(os.path.join(JOBDIR, f))))
        pd.DataFrame(rows).to_csv(os.path.join(RES, "final_all_folds.csv"), index=False)
        print(f"collected {len(rows)} rows from {len([f for f in os.listdir(JOBDIR) if f.endswith('.json')])} jobs")
        sys.exit(0)
    t0 = time.time()
    jobs = all_jobs()
    Parallel(n_jobs=int(os.environ.get("NJOBS", "2")))(delayed(run_job)(*j) for j in jobs)
    done = len([f for f in os.listdir(JOBDIR) if f.endswith(".json")])
    print(f"{done}/{len(jobs)} jobs saved, {time.time() - t0:.0f} s this session")
