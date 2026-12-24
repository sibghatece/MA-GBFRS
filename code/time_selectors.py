"""
time_selectors.py  -  run times of all selectors, measured one after another on the same processor core

Jobs: the first nine datasets x 7 noise levels x first training fold, one process, one thread. For methods whose
grid values share one stored search (analyze_v2.SHARED) only the run that computes the search is timed.
MA-GBFRS is also timed with its nested tuning: 8 values of T on 3 inner folds with the scoring of the subsets, and one
final run on the whole training fold.

Usage:  python time_selectors.py      (30 to 60 minutes)
Writes results/v2/selector_times.csv: method, dataset, noise, sec (mean of one run), nested (s per fold, MA-GBFRS only).
"""
import json
import os
import tempfile
import warnings
warnings.filterwarnings("ignore")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
import analyze_v2 as AN
import run_v2 as R

if __name__ == "__main__":
    R.JOBDIR = tempfile.mkdtemp()
    meths = [m for m in AN.MAIN if m != "ALL"]
    R.OPT_ONLY = set(meths) - {"MA-GBFRS"}                          # no inner runs for the other methods
    out = []
    for ds in R.G.DATASETS:
        X, y = R.G.load_dataset(ds)
        tr, te = next(iter(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=R.SEED).split(X, y)))
        for rate in R.NOISE:
            for m in meths:
                R.run_job(ds, rate, 0, 0, tr, te, m)
                r = pd.DataFrame(json.load(open(R.job_path((ds, rate, 0, 0, None, None, m)))))
                out.append(dict(method=m, dataset=ds, noise=rate, sec=AN.timed_runs(r).sec.mean(),
                                nested=r.sec_inner.sum() + r.sec.mean() if m == "MA-GBFRS" else None))
        print(ds, "done", flush=True)
    pd.DataFrame(out).round(5).to_csv(os.path.join(R.RES, "v2", "selector_times.csv"), index=False)
