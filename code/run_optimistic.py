"""
run_optimistic.py  -  optimistic protocol used in the published papers
Same confirmation folds as run_final.py (repeated stratified 5-fold, 2 repeats, seed 777), same label noise
(training labels only, clean test folds), kNN (k = 5). Feature selection on the training fold.
For every method, each value of its parameter grid is run and its test accuracy stored; the summary then
reports, per dataset and noise level, the grid value with the highest mean test accuracy over the 10 folds
(the "highest classification accuracy over the parameter range" reporting of HANDI, FNRS and GBFRS).
Parameter-free methods (Proposed, Gest, Gsigov, FRDMAR, FRFS, ALL) have a single value.
Resumable: jobs saved to optim_jobs/<key>.json.

Usage:  python run_optimistic.py           run missing jobs
        python run_optimistic.py collect   merge into optim_all_folds.csv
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

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
sys.path.insert(0, HERE)
import gbfrs_lib as G
import run_final as F

JOBDIR = os.path.join(ROOT, "jobs", "optimistic")


def run_job(name, rate, rep, fold, tr, te):
    warnings.filterwarnings("ignore")
    key = f"{name}__n{int(round(rate * 100)):02d}__r{rep}__f{fold}"
    out = os.path.join(JOBDIR, key + ".json")
    if os.path.exists(out):
        return
    X, y = G.load_dataset(name)
    sc = G.minmax_fit(X[tr])
    Xtr, Xte = sc(X[tr]), sc(X[te])
    ytr = G.add_label_noise(y[tr], rate, np.random.RandomState(7919 * rep + 31 * fold + int(rate * 100) + F.SEED))
    yte = y[te]
    seed = 100 * rep + fold
    rows = []
    m = KNeighborsClassifier(n_neighbors=5).fit(Xtr, ytr)
    rows.append(dict(method="ALL", param="", nfeat=X.shape[1], acc=float(np.mean(m.predict(Xte) == yte))))
    for mname, (fn, grid) in F.METHODS.items():
        for p in grid:
            sel = fn(Xtr, ytr, p, np.random.RandomState(seed))
            if not sel:
                sel = list(range(X.shape[1]))
            mm = KNeighborsClassifier(n_neighbors=5).fit(Xtr[:, sel], ytr)
            rows.append(dict(method=mname, param=json.dumps(p), nfeat=len(sel),
                             acc=float(np.mean(mm.predict(Xte[:, sel]) == yte))))
    for r in rows:
        r.update(dataset=name, noise=rate, rep=rep, fold=fold)
    tmp = out + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(rows, fh)
    os.replace(tmp, out)


if __name__ == "__main__":
    os.makedirs(JOBDIR, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "collect":
        rows = []
        for f in sorted(os.listdir(JOBDIR)):
            if f.endswith(".json"):
                rows.extend(json.load(open(os.path.join(JOBDIR, f))))
        pd.DataFrame(rows).to_csv(os.path.join(RES, "optim_all_folds.csv"), index=False)
        print(f"collected {len(rows)} rows")
        sys.exit(0)
    t0 = time.time()
    jobs = F.all_jobs()
    Parallel(n_jobs=int(os.environ.get("NJOBS", "2")))(delayed(run_job)(*j) for j in jobs)
    done = len([f for f in os.listdir(JOBDIR) if f.endswith(".json")])
    print(f"{done}/{len(jobs)} jobs saved, {time.time() - t0:.0f} s")
