"""
check_rerun.py  -  rerun one training/test split from the code and compare it with the stored results

For the chosen dataset, noise level and fold, every method is run again with every value of its parameter
grid, and the selected features and the accuracies of the three classifiers are compared with the rows in
results/v2_folds/. About one percent of the granular-ball rows can differ between computers, because k-means
and the greedy search break floating-point ties; the script prints how many do.

Usage:  python check_rerun.py [dataset] [noise] [fold 0-9] [method ...]
        python check_rerun.py                       (zoo, 0.2, fold 7, every method; about two minutes)
        python check_rerun.py wine 0.1 0 GBFRS MA-GBFRS MA-GBFRS-PF
"""
import json
import os
import sys
import tempfile
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
import analyze_v2 as AN
import run_v2 as R


def main():
    a = sys.argv[1:]
    name, rate, k = (a + ["zoo", "0.2", "7"][len(a):])[:3]
    rate, k = float(rate), int(k)
    methods = a[3:] or ["ALL"] + list(R.METHODS)
    rep, fold = divmod(k, 5)
    X, y = R.G.load_dataset(name)
    tr, te = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=777).split(X, y))[k]
    old = AN.read_folds()
    old = old[(old.dataset == name) & (old.noise.round(2) == rate) & (old.rep == rep) & (old.fold == fold)]
    R.JOBDIR = tempfile.mkdtemp()
    total = same = 0
    for m in methods:
        R.run_job(name, rate, rep, fold, tr, te, m)
        new = pd.DataFrame(json.load(open(R.job_path((name, rate, rep, fold, None, None, m)))))
        o = old[old.method == m].reset_index(drop=True)
        assert len(o) == len(new), (m, len(o), len(new))
        cols = ["test_knn", "test_cart", "test_svm"]
        eq = ((o[cols] - new[cols]).abs() < 1e-9).all(axis=1) & (o.sel.fillna("") == new.sel)
        total += len(o); same += int(eq.sum())
        print(f"{m:12s} {int(eq.sum())} of {len(o)} parameter values identical", flush=True)
    print(f"{name}, noise {rate}, fold {k}: {same} of {total} rows identical to results/v2_folds/{name}.csv.gz")


if __name__ == "__main__":
    main()
